# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Threshold-pruned exchange and exact merge of the key-sharded DSA decode Top-K (CuTe DSL, SM100 / SM103).

Rank ``w`` of ``W`` holds each decode row's exact local Top-``L`` (local column indices from the local radix Top-K)
over the row's 64-token key blocks ``b % W == w``. Three launches per call, one CTA per row each, build the row's
global Top-``K`` on every rank:

* ladder: the CTA turns the list into keys, sorts them descending (bitonic: registers, warp shuffles and shared
  memory), keeps them for the next launch and sends every rank a ladder of ``P`` keys: the ``t_j``-th largest for
  ``t_j = (j + 1) * K / (4 W)`` (``j < P - 1``, while ``t_j`` is within the list) and the list's smallest key;
* push: it waits for every rank's ladder and takes the bound ``T``: the largest ladder key ``v`` with
  ``sum_w count_w(v) >= K``, where ``count_w(v)`` is the largest ladder rank of rank ``w`` whose key is ``>= v`` (rank
  ``w`` holds at least that many keys ``>= v``). So ``T`` is at most the row's ``K``-th key, and every rank computes
  the same ``T`` from the same ladders. It sends every rank its listed keys ``>= T`` (a prefix of the sorted list) and
  a header: their count, whether the list holds all of the rank's keys, and the score of the list's smallest key;
* merge: it waits for every rank's header and keys, selects the ``K`` largest received keys (MSB radix select in
  shared memory) and checks the certificate: a rank whose list does not hold all its keys and whose smallest listed
  score is not below the ``K``-th selected score may hold unsent members of the Top-``K``; such a row is re-selected
  exactly from every rank's local scores, read through the peer mappings. It writes the token indices (any order).

Keys: ``(ordered fp32 score << 32) | (2^32 - 1 - token)``; a larger key is a better candidate and ties at a score go
to the smaller token: the deterministic GVR order. The certificate compares scores only, so the local Top-K may break
ties at its boundary score in any order. The selected set is the row's exact global Top-``K`` (every token when the
row has at most ``K``), which the order + pool remap step turns into the replicated path's rows bit for bit.

Transport (Lamport): every exchanged 32-bit word of the workspace starts as ``0x80000000`` (empty). Senders store
their words into every rank's workspace (one multicast store, or one store per peer mapping); a receiver polls until
none of the words it needs is empty and re-arms the words it read once it has used them. A key's score word is never
``0x80000000``: that ordered value belongs to the score bit pattern ``0xFFFFFFFF`` (a negative NaN with a full
payload), which takes the next value. The receive slots alternate by the parity of a device call counter that the
merge's last CTA advances after every CTA has read it; a rank writes a slot again two calls later, after every peer
has re-armed it (it has received every peer's keys of the call in between).

Calls on a workspace must be made in the same order on every rank of the group. The local scores (fallback reads
them through the peer mappings) are overwritten by the next call's logits on each rank; the TP collectives between
two indexer calls order that after every peer's merge.

For low-row batches (``rows <= ONESHOT_MAX_ROWS``), :class:`OneShotKeyShardMergeRemapKernel` collapses the
three exchange launches and the order + pool-remap launch into one PDL launch on the same workspace (zero extra
memory, identical ``state[0]`` slot parity and ``0x80000000`` sentinel re-arming so 1-shot and 3-launch calls
alternate freely). Each rank either multicasts its fixed ``L`` keys (padding invalid slots with ``_ABSENT``) and
a 16-byte header in one wave, or consumes candidates pushed directly from the local Top-``L`` producer epilogue
(``pre_pushed=True``). Warp-per-rank pipelined polling settles and inline re-arms all received slots while
tracking ``[u_min, u_max]``, selects the exact global Top-K via a 1-pass range-adaptive histogram (with a 2nd
adaptive narrowing pass, compact ``<= 256`` SMEM tie resolution, and exact byte-radix / ``failing_only`` fallback),
and writes KV-pool-remapped rows either directly in deterministic cross-rank rank-major order (default) or after
an ``O(K)`` KV-independent in-SMEM ascending bitonic sort (``ordered=True`` or fallback).

For wider TP32 FP4 verification, a send-only grid publishes every local Top-L packet before an
ordered receive grid merges and remaps the winners. The receive CTAs can occupy multiple waves
without waiting on producer CTAs on the same GPU. Both grids use the existing Lamport slots.
"""

import functools
import os
from typing import List, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam

#: Tokens per index-K cache block: the unit of the key split.
TOKENS_PER_BLOCK = 64
#: Top-K of a row.
TOPK = 2048
#: Ladder keys per rank and row.
P = 8
#: Receive slots (alternating by call parity).
NUM_SLOTS = 2
#: Empty Lamport word.
SENTINEL = -2147483648
_MIN64 = -(2**63)
_MAX64 = 2**63 - 1
_INT32_MAX = 2147483647
#: Entry beyond a short list: below every real key, no empty word.
_ABSENT = 0x8000000100000001 - (1 << 64)
_ABSENT_U64 = 0x8000000100000001
#: Threads of a merge CTA.
MERGE_THREADS = 512
#: Maximum candidate keys kept register-resident in OneShotKeyShardMergeRemapKernel.
_ONESHOT_REG_KEY_CAP = 8192
#: Environment variable gating the 1-shot fused merge + order/remap kernel (default enabled).
ENV_KEY_SHARD_ONESHOT = "TRTLLM_K31_KEY_SHARD_ONESHOT"
#: Environment variable forcing ascending bitonic sort on the 1-shot fast path (default off;
#: default emits the exact FP32 Top-2048 set in deterministic rank-major order across all ranks).
ENV_KEY_SHARD_ONESHOT_ORDERED = "TRTLLM_K31_KEY_SHARD_ONESHOT_ORDERED"
#: Environment variable gating fused epilogue NVLink push from local Top-L into Lamport slots (default on).
ENV_KEY_SHARD_EPILOGUE_PUSH = "TRTLLM_K31_KEY_SHARD_EPILOGUE_PUSH"
#: Opt-in override of ``ONESHOT_MAX_ROWS``: unset = 64.
ENV_KEY_SHARD_ONESHOT_MAX_ROWS = "TRTLLM_K31_NV_KEY_SHARD_ONESHOT_MAX_ROWS"
_ONESHOT_MAX_ROWS_DEFAULT = 64


def _oneshot_max_rows() -> int:
    raw = os.environ.get(ENV_KEY_SHARD_ONESHOT_MAX_ROWS, "").strip()
    if not raw:
        return _ONESHOT_MAX_ROWS_DEFAULT
    rows = int(raw)
    if not 1 <= rows <= 512:
        raise ValueError(
            f"{ENV_KEY_SHARD_ONESHOT_MAX_ROWS}={raw!r}: expected a row bound in 1..512"
        )
    return rows


#: Maximum decode rows routed to the 1-shot kernel (larger batches use the 3-launch pruned exchange).
ONESHOT_MAX_ROWS = _oneshot_max_rows()


def key_shard_oneshot_enabled() -> bool:
    """Whether ``TRTLLM_K31_KEY_SHARD_ONESHOT`` enables the 1-shot fused merge + remap path."""
    val = os.environ.get(ENV_KEY_SHARD_ONESHOT, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def key_shard_oneshot_ordered() -> bool:
    """Whether ``TRTLLM_K31_KEY_SHARD_ONESHOT_ORDERED`` forces ascending bitonic sort on fast path."""
    val = os.environ.get(ENV_KEY_SHARD_ONESHOT_ORDERED, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def key_shard_epilogue_push_enabled() -> bool:
    """Whether ``TRTLLM_K31_KEY_SHARD_EPILOGUE_PUSH`` enables direct local-Top-L epilogue push."""
    val = os.environ.get(ENV_KEY_SHARD_EPILOGUE_PUSH, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def _bit32(w: int) -> int:
    """Signed 32-bit integer with only bit ``w`` (``0 <= w < 32``) set."""
    return -(1 << 31) if w == 31 else (1 << w)


def oneshot_smem_layout(world: int, local_k: int) -> dict:
    """Byte sizes and overlay offsets of :class:`OneShotKeyShardMergeRemapKernel` shared memory.

    ``buf`` holds ``world * local_k`` int64 candidate keys (on fallback or when ``world * local_k >
    8192``), overlaid during Phase 1 by the single-copy range-adaptive histogram (8 KiB for 512t,
    16 KiB for 1024t) and compact tie list, and during ordered / fallback Phase 2 by the 16 KiB
    ``O(TOPK)`` bitonic sort ping-pong buffers (``2 * TOPK * 4`` bytes).
    """
    n_keys = world * local_k
    keys_bytes = n_keys * 8
    threads = 1024 if n_keys >= 8192 else MERGE_THREADS
    use_reg_keys = n_keys <= _ONESHOT_REG_KEY_CAP
    hist_bins = 4096 if n_keys == 8192 else 2048
    hist_replicas = 1
    hist_overlay_bytes = (hist_replicas * hist_bins * 4) if use_reg_keys else 0
    bitonic_ping_bytes = TOPK * 4
    bitonic_pong_bytes = TOPK * 4
    bitonic_overlay_bytes = bitonic_ping_bytes + bitonic_pong_bytes
    overlay_bytes = max(hist_overlay_bytes, bitonic_overlay_bytes)
    buf_bytes = max(keys_bytes, overlay_bytes)
    win_toks_bytes = TOPK * 4
    hist_bytes = 256 * 4
    rank_vec_bytes = ((world * 4 + 15) // 16) * 16
    bc_bytes = 16
    wmin_bytes = 32 * 8
    ctr_bytes = 16
    wcnt_bytes = 32 * 4
    total_bytes = (
        buf_bytes
        + win_toks_bytes
        + hist_bytes
        + 2 * rank_vec_bytes
        + bc_bytes
        + wmin_bytes
        + ctr_bytes
        + wcnt_bytes
    )
    return {
        "world": world,
        "local_k": local_k,
        "threads": threads,
        "use_reg_keys": use_reg_keys,
        "hist_bins": hist_bins,
        "hist_replicas": hist_replicas,
        "keys_bytes": keys_bytes,
        "hist_overlay_bytes": hist_overlay_bytes,
        "bitonic_ping_offset": 0,
        "bitonic_ping_bytes": bitonic_ping_bytes,
        "bitonic_pong_offset": bitonic_ping_bytes,
        "bitonic_pong_bytes": bitonic_pong_bytes,
        "bitonic_overlay_bytes": bitonic_overlay_bytes,
        "overlay_bytes": overlay_bytes,
        "buf_bytes": buf_bytes,
        "buf_i64": buf_bytes // 8,
        "win_toks_bytes": win_toks_bytes,
        "total_bytes": total_bytes,
    }


_asm = _lam._asm
_iv = _lam._iv
_lv = _lam._lv


def _asm_pure(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Inline PTX helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "", loc=loc, ip=ip)


@dsl_user_op
def _lds64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.b64 $0, [$1];", "=l,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _sts64(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _lv(v, loc=loc, ip=ip)],
        "st.shared.b64 [$0], $1;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _sts32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_shared_add(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_shared_min_u32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
        "red.shared.min.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_shared_max_u32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
        "red.shared.max.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _hist_add_warp_coalesced(hist, bin_key, *, loc=None, ip=None):
    """Warp-coalesced shared histogram increment (all 32 lanes must execute).

    ``bin_key`` is a non-negative bin index for active lanes and ``-1`` for inactive lanes.
    """
    _asm(
        None,
        [_iv(hist, loc=loc, ip=ip), _iv(bin_key, loc=loc, ip=ip)],
        "{\n"
        ".reg .pred p_val, p_same, p_all, p_lead;\n"
        ".reg .b32 b0, mm, tmp, addr;\n"
        "setp.ge.s32 p_val, $1, 0;\n"
        "shfl.sync.idx.b32 b0, $1, 0, 0x1f, 0xffffffff;\n"
        "setp.eq.s32 p_same, $1, b0;\n"
        "vote.sync.all.pred p_all, p_same, 0xffffffff;\n"
        "@!p_all bra L_os_mixed;\n"
        "mov.u32 tmp, %laneid;\n"
        "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
        "shl.b32 addr, b0, 2;\n"
        "add.u32 addr, $0, addr;\n"
        "@p_lead red.shared.add.u32 [addr], 32;\n"
        "bra L_os_done;\n"
        "L_os_mixed:\n"
        "match.any.sync.b32 mm, $1, 0xffffffff;\n"
        "mov.u32 tmp, %lanemask_lt;\n"
        "and.b32 tmp, mm, tmp;\n"
        "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
        "popc.b32 tmp, mm;\n"
        "shl.b32 addr, $1, 2;\n"
        "add.u32 addr, $0, addr;\n"
        "@p_lead red.shared.add.u32 [addr], tmp;\n"
        "L_os_done:\n"
        "}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _hist_try_add_bulk(hist, b0, thr_same, bulk_cnt: cutlass.Constexpr, *, loc=None, ip=None):
    """Fast-path warp-wide bulk coalesce: returns 1 if all lanes have ``thr_same != 0`` and same ``b0``."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(hist, loc=loc, ip=ip), _iv(b0, loc=loc, ip=ip), _iv(thr_same, loc=loc, ip=ip)],
            "{\n"
            ".reg .pred p_same, p_all, p_val, p_lead;\n"
            ".reg .b32 ref, tmp, addr;\n"
            "shfl.sync.idx.b32 ref, $2, 0, 0x1f, 0xffffffff;\n"
            "setp.ne.s32 p_same, $3, 0;\n"
            "setp.eq.and.s32 p_same, $2, ref, p_same;\n"
            "vote.sync.all.pred p_all, p_same, 0xffffffff;\n"
            "setp.ge.s32 p_val, ref, 0;\n"
            "mov.u32 tmp, %laneid;\n"
            "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
            "and.pred p_lead, p_lead, p_all;\n"
            "shl.b32 addr, ref, 2;\n"
            "add.u32 addr, $1, addr;\n"
            f"@p_lead red.shared.add.u32 [addr], {bulk_cnt};\n"
            "selp.u32 $0, 1, 0, p_all;\n"
            "}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _hist_try_add128(hist, b0, b1, b2, b3, *, loc=None, ip=None):
    """Fast-path warp-wide 128-element coalesce: returns 1 if all 128 keys are identical."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(x, loc=loc, ip=ip) for x in (hist, b0, b1, b2, b3)],
            "{\n"
            ".reg .pred p_same, p_all, p_val, p_lead;\n"
            ".reg .b32 ref, tmp, addr;\n"
            "shfl.sync.idx.b32 ref, $2, 0, 0x1f, 0xffffffff;\n"
            "setp.eq.s32 p_same, $2, ref;\n"
            "setp.eq.and.s32 p_same, $3, ref, p_same;\n"
            "setp.eq.and.s32 p_same, $4, ref, p_same;\n"
            "setp.eq.and.s32 p_same, $5, ref, p_same;\n"
            "vote.sync.all.pred p_all, p_same, 0xffffffff;\n"
            "setp.ge.s32 p_val, ref, 0;\n"
            "mov.u32 tmp, %laneid;\n"
            "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
            "and.pred p_lead, p_lead, p_all;\n"
            "shl.b32 addr, ref, 2;\n"
            "add.u32 addr, $1, addr;\n"
            "@p_lead red.shared.add.u32 [addr], 128;\n"
            "selp.u32 $0, 1, 0, p_all;\n"
            "}",
            "=r,r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_shared_add(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.b32 $0, [$1];", "=r,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ldv32(addr, *, loc=None, ip=None):
    """32-bit read past L1 (the call counter, a peer's scores)."""
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.volatile.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldcg32(addr, *, loc=None, ip=None):
    """32-bit L1-bypassing global load (hits coherent local/peer L2 for peer score reads)."""
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.cg.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldcg_v4(addr, *, loc=None, ip=None):
    """16-byte L1-bypassing global load (hits coherent local/peer L2 for pipelined peer reads)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldcg_v4_pred(addr, pred, *, loc=None, ip=None):
    """Predicated 16-byte L1-bypassing global load (returns zeros when ``pred == 0``)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip), _iv(pred, loc=loc, ip=ip)],
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $5, 0;\n"
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;\n"
        "@p ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];\n"
        "}",
        "=r,=r,=r,=r,l,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_v2(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _ldg64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(), [_lv(addr, loc=loc, ip=ip)], "ld.global.b64 $0, [$1];", "=l,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _stg32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mkkey(bits, token, *, loc=None, ip=None):
    """Order key of an fp32 score (raw bits) at ``token``."""
    return Int64(
        _asm(
            T.i64(),
            [_iv(bits, loc=loc, ip=ip), _iv(token, loc=loc, ip=ip)],
            "{\n.reg .b32 o, x, lo;\n.reg .pred p;\n"
            "setp.lt.s32 p, $1, 0;\nxor.b32 x, $1, 0x7fffffff;\nselp.b32 o, x, $1, p;\n"
            "setp.eq.u32 p, o, 0x80000000;\nselp.b32 o, 0x80000001, o, p;\n"
            "not.b32 lo, $2;\nmov.b64 $0, {lo, o};\n}",
            "=l,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _score_u_hi(bits, *, loc=None, ip=None):
    """Unsigned 32-bit order-preserving score word (high word of ``_mkkey ^ _MIN64``)."""
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(bits, loc=loc, ip=ip)],
            "{\n.reg .b32 o, x;\n.reg .pred p;\n"
            "setp.lt.s32 p, $1, 0;\nxor.b32 x, $1, 0x7fffffff;\nselp.b32 o, x, $1, p;\n"
            "setp.eq.u32 p, o, 0x80000000;\nselp.b32 o, 0x80000001, o, p;\n"
            "xor.b32 $0, o, 0x80000000;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _split(v, *, loc=None, ip=None):
    """(low word, high word) of a 64-bit value."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_lv(v, loc=loc, ip=ip)],
        "mov.b64 {$0, $1}, $2;",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _join(lo, hi, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_iv(lo, loc=loc, ip=ip), _iv(hi, loc=loc, ip=ip)],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _byte(v, shift, *, loc=None, ip=None):
    """Bits [shift, shift + 8) of a 64-bit value."""
    return Int32(
        _asm(
            T.i32(),
            [_lv(v, loc=loc, ip=ip), _iv(shift, loc=loc, ip=ip)],
            "{\n.reg .b64 x;\nshr.b64 x, $1, $2;\ncvt.u32.u64 $0, x;\nand.b32 $0, $0, 255;\n}",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shr64(v, shift, *, loc=None, ip=None):
    """Logical right shift (amounts >= 64 give 0)."""
    return Int64(
        _asm(
            T.i64(),
            [_lv(v, loc=loc, ip=ip), _iv(shift, loc=loc, ip=ip)],
            "shr.b64 $0, $1, $2;",
            "=l,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shl64(v, shift, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_lv(v, loc=loc, ip=ip), _iv(shift, loc=loc, ip=ip)],
            "shl.b64 $0, $1, $2;",
            "=l,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max64(a, b, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_lv(a, loc=loc, ip=ip), _lv(b, loc=loc, ip=ip)],
            "max.s64 $0, $1, $2;",
            "=l,l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min64(a, b, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_lv(a, loc=loc, ip=ip), _lv(b, loc=loc, ip=ip)],
            "min.s64 $0, $1, $2;",
            "=l,l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sel64(flag, a, b, *, loc=None, ip=None):
    """``a`` if ``flag`` != 0 else ``b``."""
    return Int64(
        _asm(
            T.i64(),
            [_iv(flag, loc=loc, ip=ip), _lv(a, loc=loc, ip=ip), _lv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nselp.b64 $0, $2, $3, p;\n}",
            "=l,r,l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor64(v, mask, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_lv(v, loc=loc, ip=ip), _iv(mask, loc=loc, ip=ip)],
            "{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, $1;\n"
            "shfl.sync.bfly.b32 lo, lo, $2, 0x1f, 0xffffffff;\n"
            "shfl.sync.bfly.b32 hi, hi, $2, 0x1f, 0xffffffff;\nmov.b64 $0, {lo, hi};\n}",
            "=l,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor32(v, mask, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip), _iv(mask, loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx32(v, src, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip), _iv(src, loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot(flag, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(flag, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _set_winner_bit(addr, mask, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0],$1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _prefix_bitmap_emit(
    keys,
    win_toks,
    wcnt,
    table_row,
    table_width,
    shift,
    page_mask,
    stride_factor,
    layer_term,
    orow,
    t,
    lane,
    warp,
    words_per_thread: cutlass.Constexpr[int] = 10,
):
    # Each worker scans pairs of 32-token words. Preserve intra-word ranks before
    # replacing the bitmap with the offsets of the sorted tokens.
    for j in cutlass.range_constexpr(words_per_thread):
        _sts32(keys + (t + j * 512) * 4, Int32(0))
    cute.arch.barrier()
    chosen = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
    low = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
    pool = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
    for j in cutlass.range_constexpr(4):
        tok = _lds32(win_toks + (t + j * 512) * 4)
        in_range = (tok >= 0) & (tok < 512 * 32 * words_per_thread)
        safe_token = cutlass.select_(in_range, tok, Int32(0))
        chosen[j] = safe_token
        if in_range:
            _set_winner_bit(keys + (safe_token >> 5) * 4, Int32(1) << (safe_token & 31))
        pool[j] = _winner_pool_row(
            safe_token, table_row, table_width, shift, page_mask, stride_factor, layer_term
        )
    cute.arch.barrier()
    for j in cutlass.range_constexpr(4):
        tok = chosen[j]
        low[j] = _popc(_lds32(keys + (tok >> 5) * 4) & ((Int32(1) << (tok & 31)) - 1))
    pref = cute.make_rmem_tensor(cute.make_layout((words_per_thread,)), Int32)
    total = Int32(0)
    for j in cutlass.range_constexpr(words_per_thread // 2):
        one, two = _lds_v2(keys + (t * words_per_thread + 2 * j) * 4)
        pref[2 * j] = total
        total += _popc(one)
        pref[2 * j + 1] = total
        total += _popc(two)
    incl = _warp_inclusive_sum(total)
    if lane == 31:
        _sts32(wcnt + warp * 4, incl)
    cute.arch.barrier()
    words = Int32(0)
    if lane < 16:
        words = _lds32(wcnt + lane * 4)
    word_scan = _warp_inclusive_sum(words)
    complete = Int32(_shfl_idx32(word_scan, 15) == TOPK)
    if complete != 0:
        preceding = _shfl_idx32(word_scan - words, warp) + incl - total
        for j in cutlass.range_constexpr(words_per_thread):
            _sts32(keys + (t * words_per_thread + j) * 4, preceding + pref[j])
        cute.arch.barrier()
        for j in cutlass.range_constexpr(4):
            position = _lds32(keys + (chosen[j] >> 5) * 4) + low[j]
            _stg32(orow + Int64(position) * 4, pool[j])
    return complete


@dsl_user_op
def _popc(v, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_iv(v, loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _top_bit(v, *, loc=None, ip=None):
    """Index of the highest set bit (v != 0)."""
    return Int32(
        _asm(T.i32(), [_iv(v, loc=loc, ip=ip)], "bfind.u32 $0, $1;", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _low_bit(v, *, loc=None, ip=None):
    """Index of the lowest set bit (v != 0)."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "{\n.reg .b32 x;\nbrev.b32 x, $1;\nbfind.shiftamt.u32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %lanemask_lt;", "=r", loc=loc, ip=ip))


@dsl_user_op
def _warp_suffix_sum(v, *, loc=None, ip=None):
    """Sum over this lane and the lanes above it."""
    body = "".join(
        f"shfl.sync.down.b32 t|p, x, {o}, 0x1f, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for o in (1, 2, 4, 8, 16)
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean_pair(w0, w1, w2, w3, second, *, loc=None, ip=None):
    """1 if words 0-1 have arrived and, when ``second`` != 0, words 2-3 too."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(x, loc=loc, ip=ip) for x in (w0, w1, w2, w3, second)],
            "{\n.reg .pred p, q;\n"
            "setp.ne.b32 p, $1, 0x80000000;\nsetp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "setp.ne.b32 q, $3, 0x80000000;\nsetp.ne.and.b32 q, $4, 0x80000000, q;\n"
            "setp.eq.or.s32 q, $5, 0, q;\nand.pred p, p, q;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_v4_zero(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        "st.shared.v4.b32 [$0], {0, 0, 0, 0};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _sts_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(x, loc=loc, ip=ip) for x in (addr, v0, v1, v2, v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v2(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _sts_v2(addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v2_zero(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        "st.shared.v2.b32 [$0], {0, 0};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v2(addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bfe32(v, pos, width, *, loc=None, ip=None):
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(v, loc=loc, ip=ip), _iv(pos, loc=loc, ip=ip), _iv(width, loc=loc, ip=ip)],
            "bfe.u32 $0, $1, $2, $3;",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ushr32(v, shift, *, loc=None, ip=None):
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(v, loc=loc, ip=ip), _iv(shift, loc=loc, ip=ip)],
            "shr.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min_u32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "min.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_u32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "max.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_min_u32(v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "redux.sync.min.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_max_u32(v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_inclusive_sum(v, *, loc=None, ip=None):
    body = "".join(
        f"shfl.sync.up.b32 t|p, x, {o}, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for o in (1, 2, 4, 8, 16)
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_sum_s32(v, *, loc=None, ip=None):
    body = "".join(
        f"shfl.sync.bfly.b32 t, x, {o}, 0x1f, 0xffffffff;\nadd.s32 x, x, t;\n"
        for o in (16, 8, 4, 2, 1)
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_min_s32(v, *, loc=None, ip=None):
    body = "".join(
        f"shfl.sync.bfly.b32 t, x, {o}, 0x1f, 0xffffffff;\nmin.s32 x, x, t;\n"
        for o in (16, 8, 4, 2, 1)
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bitonic_k2_k4_init(v0, v1, v2, v3, asc4, *, loc=None, ip=None):
    """Sort 4 signed int32s ascending (asc4 != 0) or descending (asc4 == 0) in 5 compare-swaps."""
    ptx = (
        "{\n"
        ".reg .s32 a, b, c, d, t0, t1, t2, t3;\n"
        ".reg .pred p;\n"
        "min.s32 a, $4, $5; max.s32 b, $4, $5;\n"
        "min.s32 c, $6, $7; max.s32 d, $6, $7;\n"
        "min.s32 t0, a, c; max.s32 t2, a, c;\n"
        "min.s32 t1, b, d; max.s32 t3, b, d;\n"
        "min.s32 a, t1, t2; max.s32 b, t1, t2;\n"
        "setp.ne.s32 p, $8, 0;\n"
        "selp.s32 $0, t0, t3, p;\n"
        "selp.s32 $1, a,  b,  p;\n"
        "selp.s32 $2, b,  a,  p;\n"
        "selp.s32 $3, t3, t0, p;\n"
        "}"
    )
    res = _asm_pure(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(x, loc=loc, ip=ip) for x in (v0, v1, v2, v3, asc4)],
        ptx,
        "=r,=r,=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bitonic_j2_j1_x4(v0, v1, v2, v3, asc, *, loc=None, ip=None):
    """In-register bitonic compare-swap steps j=2 and j=1 across 4 elements."""
    ptx = (
        "{\n"
        ".reg .s32 a0, a1, a2, a3, lo0, hi0, lo1, hi1;\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $8, 0;\n"
        "min.s32 lo0, $4, $6; max.s32 hi0, $4, $6;\n"
        "min.s32 lo1, $5, $7; max.s32 hi1, $5, $7;\n"
        "selp.s32 a0, lo0, hi0, p; selp.s32 a2, hi0, lo0, p;\n"
        "selp.s32 a1, lo1, hi1, p; selp.s32 a3, hi1, lo1, p;\n"
        "min.s32 lo0, a0, a1; max.s32 hi0, a0, a1;\n"
        "min.s32 lo1, a2, a3; max.s32 hi1, a2, a3;\n"
        "selp.s32 $0, lo0, hi0, p; selp.s32 $1, hi0, lo0, p;\n"
        "selp.s32 $2, lo1, hi1, p; selp.s32 $3, hi1, lo1, p;\n"
        "}"
    )
    res = _asm_pure(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(x, loc=loc, ip=ip) for x in (v0, v1, v2, v3, asc)],
        ptx,
        "=r,=r,=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bitonic_shfl_x4(v0, v1, v2, v3, d_const: cutlass.Constexpr, keep_min, *, loc=None, ip=None):
    """4-wide warp-shuffle bitonic compare-swap at lane distance ``d_const``."""
    ptx = (
        "{\n"
        ".reg .s32 o0, o1, o2, o3, lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;\n"
        ".reg .pred p;\n"
        f"shfl.sync.bfly.b32 o0, $4, {d_const}, 0x1f, 0xffffffff;\n"
        f"shfl.sync.bfly.b32 o1, $5, {d_const}, 0x1f, 0xffffffff;\n"
        f"shfl.sync.bfly.b32 o2, $6, {d_const}, 0x1f, 0xffffffff;\n"
        f"shfl.sync.bfly.b32 o3, $7, {d_const}, 0x1f, 0xffffffff;\n"
        "setp.ne.s32 p, $8, 0;\n"
        "min.s32 lo0, $4, o0; max.s32 hi0, $4, o0;\n"
        "min.s32 lo1, $5, o1; max.s32 hi1, $5, o1;\n"
        "min.s32 lo2, $6, o2; max.s32 hi2, $6, o2;\n"
        "min.s32 lo3, $7, o3; max.s32 hi3, $7, o3;\n"
        "selp.s32 $0, lo0, hi0, p;\n"
        "selp.s32 $1, lo1, hi1, p;\n"
        "selp.s32 $2, lo2, hi2, p;\n"
        "selp.s32 $3, lo3, hi3, p;\n"
        "}"
    )
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(x, loc=loc, ip=ip) for x in (v0, v1, v2, v3, keep_min)],
        ptx,
        "=r,=r,=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _minmax_sel_x4(v0, v1, v2, v3, o0, o1, o2, o3, keep_min, *, loc=None, ip=None):
    """4-wide compare-select for cross-warp shared-memory bitonic exchange."""
    ptx = (
        "{\n"
        ".reg .s32 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $12, 0;\n"
        "min.s32 lo0, $4, $8;  max.s32 hi0, $4, $8;\n"
        "min.s32 lo1, $5, $9;  max.s32 hi1, $5, $9;\n"
        "min.s32 lo2, $6, $10; max.s32 hi2, $6, $10;\n"
        "min.s32 lo3, $7, $11; max.s32 hi3, $7, $11;\n"
        "selp.s32 $0, lo0, hi0, p;\n"
        "selp.s32 $1, lo1, hi1, p;\n"
        "selp.s32 $2, lo2, hi2, p;\n"
        "selp.s32 $3, lo3, hi3, p;\n"
        "}"
    )
    res = _asm_pure(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(x, loc=loc, ip=ip) for x in (v0, v1, v2, v3, o0, o1, o2, o3, keep_min)],
        ptx,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bitonic_j1_x2(v0, v1, asc, *, loc=None, ip=None):
    """In-register bitonic compare-swap step j=1 across 2 elements."""
    ptx = (
        "{\n.reg .s32 lo, hi;\n.reg .pred p;\n"
        "min.s32 lo, $2, $3; max.s32 hi, $2, $3;\n"
        "setp.ne.s32 p, $4, 0;\n"
        "selp.s32 $0, lo, hi, p; selp.s32 $1, hi, lo, p;\n}"
    )
    res = _asm_pure(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip), _iv(asc, loc=loc, ip=ip)],
        ptx,
        "=r,=r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _bitonic_shfl_x2(v0, v1, d_const: cutlass.Constexpr, keep_min, *, loc=None, ip=None):
    """2-wide warp-shuffle bitonic compare-swap at lane distance ``d_const``."""
    ptx = (
        "{\n.reg .s32 o0, o1, lo0, hi0, lo1, hi1;\n.reg .pred p;\n"
        f"shfl.sync.bfly.b32 o0, $2, {d_const}, 0x1f, 0xffffffff;\n"
        f"shfl.sync.bfly.b32 o1, $3, {d_const}, 0x1f, 0xffffffff;\n"
        "setp.ne.s32 p, $4, 0;\n"
        "min.s32 lo0, $2, o0; max.s32 hi0, $2, o0;\n"
        "min.s32 lo1, $3, o1; max.s32 hi1, $3, o1;\n"
        "selp.s32 $0, lo0, hi0, p; selp.s32 $1, lo1, hi1, p;\n}"
    )
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip), _iv(keep_min, loc=loc, ip=ip)],
        ptx,
        "=r,=r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _minmax_sel_x2(v0, v1, o0, o1, keep_min, *, loc=None, ip=None):
    """2-wide compare-select for cross-warp shared-memory bitonic exchange."""
    ptx = (
        "{\n.reg .s32 lo0, hi0, lo1, hi1;\n.reg .pred p;\n"
        "setp.ne.s32 p, $6, 0;\n"
        "min.s32 lo0, $2, $4; max.s32 hi0, $2, $4;\n"
        "min.s32 lo1, $3, $5; max.s32 hi1, $3, $5;\n"
        "selp.s32 $0, lo0, hi0, p; selp.s32 $1, lo1, hi1, p;\n}"
    )
    res = _asm_pure(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(x, loc=loc, ip=ip) for x in (v0, v1, o0, o1, keep_min)],
        ptx,
        "=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


# ---------------------------------------------------------------------------
# Shared device code
# ---------------------------------------------------------------------------


@cute.jit
def _local_count(n: Int32, w, world: cutlass.Constexpr):
    """Tokens below ``n`` in the 64-token blocks ``b % world == w``."""
    full = n // TOKENS_PER_BLOCK
    owned = (full - w + (world - 1)) // world
    if owned < 0:
        owned = Int32(0)
    part = Int32(0)
    if full % world == w:
        part = n - full * TOKENS_PER_BLOCK
    return owned * TOKENS_PER_BLOCK + part


@cute.jit
def _token(i: Int32, w, world: cutlass.Constexpr):
    """Token of local column ``i`` of rank ``w``."""
    return ((i >> 6) * world + w) * TOKENS_PER_BLOCK + (i & (TOKENS_PER_BLOCK - 1))


@cute.jit
def _row_len(kv_lens: Int64, next_n: Int32, r):
    """Keys visible to decode row ``r`` (verify row ``r % next_n`` of sequence ``r // next_n``)."""
    seq = r // next_n
    return _ldg32(kv_lens + Int64(seq) * 4) - next_n + 1 + (r - seq * next_n)


@cute.jit
def _poll_v4(addr: Int64, second: Int32, max_spin: Int32, state: Int64):
    """The 16 bytes at ``addr`` once words 0-1 (and 2-3 when ``second``) have arrived; a wait longer than
    ``max_spin`` polls is counted in ``state[3]`` and given up."""
    w = _lam.ld_volatile_v4(addr)
    ok = _clean_pair(w[0], w[1], w[2], w[3], second)
    n = Int32(0)
    while ok == 0:
        w = _lam.ld_volatile_v4(addr)
        ok = _clean_pair(w[0], w[1], w[2], w[3], second)
        n = n + 1
        if n >= max_spin and ok == 0:
            _lam.atom_add_relaxed_u32(state + Int64(12), Int32(1))
            _trap()
    return w


@dsl_user_op
def _st_relaxed_sys_v2_b64(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    """16-byte relaxed system-scope store as two 64-bit elements (LL64 peer push)."""
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
        "{\n.reg .b64 q0, q1;\n"
        "mov.b64 q0, {$1, $2};\n"
        "mov.b64 q1, {$3, $4};\n"
        "st.relaxed.sys.global.v2.b64 [$0], {q0, q1};\n}",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clz32(v, *, loc=None, ip=None):
    return Int32(
        _asm_pure(T.i32(), [_iv(v, loc=loc, ip=ip)], "clz.b32 $0, $1;", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _add_u32(a, b, *, loc=None, ip=None):
    """Wrapping 32-bit unsigned add."""
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "add.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sub_u32(a, b, *, loc=None, ip=None):
    """Wrapping 32-bit unsigned subtract."""
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "sub.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _score_prefix_bin(ordered):
    """Split the three positive FP32 ranges spanning [0.5, 32) into finer power-of-two bins."""
    key = Uint32(ordered)
    high = Int32(key >> Uint32(24))
    first = high + 255 * Int32(high > 0xBF) + 511 * Int32(high > 0xC0) + 1023 * Int32(high > 0xC1)
    shift = Int32(24)
    if high == 0xBF:
        shift = Int32(16)
    elif high == 0xC0:
        shift = Int32(15)
    elif high == 0xC1:
        shift = Int32(14)
    return first + Int32((key & Uint32(0xFFFFFF)) >> Uint32(shift))


@cute.jit
def _score_prefix_range(bucket):
    """Return the inclusive low key and the number of unresolved bits of a nonempty bin."""
    high = bucket
    first = bucket
    shift = Int32(24)
    if bucket >= 1983:
        high = bucket - Int32(1789)
    elif bucket >= 959:
        high, first, shift = Int32(0xC1), Int32(959), Int32(14)
    elif bucket >= 447:
        high, first, shift = Int32(0xC0), Int32(447), Int32(15)
    elif bucket >= 191:
        high, first, shift = Int32(0xBF), Int32(191), Int32(16)
    low = (Uint32(high) << Uint32(24)) | (Uint32(bucket - first) << Uint32(shift))
    return low.bitcast(Int32), shift


@dsl_user_op
def _sub_ushr_clamp(u_hi, u_min, sh, max_bin, *, loc=None, ip=None):
    """Unsigned ``min(((uint32)(u_hi - u_min)) >> sh, max_bin)``."""
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(x, loc=loc, ip=ip) for x in (u_hi, u_min, sh, max_bin)],
            "{\n.reg .u32 d, b;\nsub.u32 d, $1, $2;\nshr.u32 b, d, $3;\nmin.u32 $0, b, $4;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _in_u32_span(u_hi, u_lo, span, *, loc=None, ip=None):
    """1 iff ``((uint32)(u_hi - u_lo)) <= (uint32)span``, else 0."""
    return Int32(
        _asm_pure(
            T.i32(),
            [_iv(x, loc=loc, ip=ip) for x in (u_hi, u_lo, span)],
            "{\n.reg .u32 d;\n.reg .pred p;\n"
            "sub.u32 d, $1, $2;\n"
            "setp.le.u32 p, d, $3;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mkkey_u64_from_bits(bits, token, *, loc=None, ip=None):
    return cutlass.Uint64(
        _asm(
            T.i64(),
            [_iv(bits, loc=loc, ip=ip), _iv(token, loc=loc, ip=ip)],
            "{\n.reg .b32 o, x, lo;\n.reg .pred p;\n"
            "setp.lt.s32 p, $1, 0;\nxor.b32 x, $1, 0x7fffffff;\nselp.b32 o, x, $1, p;\n"
            "setp.eq.u32 p, o, 0x80000000;\nselp.b32 o, 0x80000001, o, p;\n"
            "not.b32 lo, $2;\nmov.b64 $0, {lo, o};\n}",
            "=l,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mkkey_u64_from_fkey(uk, token, *, loc=None, ip=None):
    return cutlass.Uint64(
        _asm(
            T.i64(),
            [_iv(uk, loc=loc, ip=ip), _iv(token, loc=loc, ip=ip)],
            "{\n.reg .b32 o, lo;\n.reg .pred p;\n"
            "xor.b32 o, $1, 0x80000000;\n"
            "setp.eq.u32 p, o, 0x80000000;\nselp.b32 o, 0x80000001, o, p;\n"
            "not.b32 lo, $2;\nmov.b64 $0, {lo, o};\n}",
            "=l,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts64_u64(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        "st.shared.u64 [$0], $1;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@cute.jit
def _send_v4(
    mcast: cutlass.Constexpr,
    world: cutlass.Constexpr,
    mc: Int64,
    peers: Int64,
    off: Int64,
    w0,
    w1,
    w2,
    w3,
):
    """16 bytes at offset ``off`` of every rank's workspace: one multicast store, or one store per peer mapping."""
    if cutlass.const_expr(mcast):
        _lam.multimem_st_v4(mc + off, w0, w1, w2, w3)
    else:
        for d in cutlass.range_constexpr(world):
            _lam.st_v4(_lam.ld_nc_u64(peers + Int64(d * 8)) + off, w0, w1, w2, w3)


@cute.jit
def _send_v4_sys(
    mcast: cutlass.Constexpr,
    world: cutlass.Constexpr,
    mc: Int64,
    peers: Int64,
    off: Int64,
    w0,
    w1,
    w2,
    w3,
):
    """16-byte multicast or relaxed system-scope LL64 peer push."""
    if cutlass.const_expr(mcast):
        _lam.multimem_st_v4(mc + off, w0, w1, w2, w3)
    else:
        for d in cutlass.range_constexpr(world):
            _st_relaxed_sys_v2_b64(_lam.ld_nc_u64(peers + Int64(d * 8)) + off, w0, w1, w2, w3)


@cute.jit
def _settle_v4(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, max_spin: Int32, state: Int64
):
    """Zero-loop fast settle for an already-issued volatile 16B load."""
    if _clean_pair(w0, w1, w2, w3, Int32(1)) == 0:
        w0, w1, w2, w3 = _poll_v4(addr, Int32(1), max_spin, state)
    return w0, w1, w2, w3


@cute.jit
def _winner_pool_row(tok, table_row, table_width, shift, page_mask, stride_factor, layer_term):
    page = tok >> shift
    out = Int32(-1)
    if page < table_width:
        entry = _ldg32(table_row + Int64(page) * 4)
        if entry >= 0:
            out = Int32(Int64(entry) * stride_factor + layer_term + Int64(tok & page_mask))
    return out


@cute.jit
def _warp_select_tie(keys, threshold, count, take, warp, lane):
    """Find the take-th largest composite key. Each warp ranks one candidate at a time."""
    for i in cutlass.range(warp, count, cute.arch.block_dim()[0] // 32, unroll=1):
        pivot = _lds64(keys + i * 8)
        greater = Int32(0)
        for j in cutlass.range(0, count, 32, unroll=1):
            other = Int64(_MIN64)
            if j + lane < count:
                other = _lds64(keys + (j + lane) * 8)
            greater = greater + _popc(_ballot(Int32(other > pivot)))
        if lane == 0 and greater == take - 1:
            _sts64(threshold, pivot)
    cute.arch.barrier()
    return _lds64(threshold)


@cute.jit
def _resolve_small_ties_smem(
    keys_buf: Int32,
    wmin: Int32,
    ties_cnt: Int32,
    take_cnt: Int32,
    t: Int32,
    warp: Int32,
    lane: Int32,
):
    """Exact ``take_cnt``-th largest Int64 key among ``ties_cnt <= 256`` unique keys in ``keys_buf``."""
    if ties_cnt <= Int32(32):
        if warp == 0:
            my_k = Int64(_MIN64)
            if lane < ties_cnt:
                my_k = _lds64(keys_buf + lane * 8)
            gt = Int32(0)
            for jj in cutlass.range(0, ties_cnt, 1, unroll=1):
                if _lds64(keys_buf + jj * 8) > my_k:
                    gt = gt + Int32(1)
            if lane < ties_cnt:
                if gt == take_cnt - Int32(1):
                    _sts64(wmin, my_k)
    else:
        if t < ties_cnt:
            my_k = _lds64(keys_buf + t * 8)
            gt = Int32(0)
            for jj in cutlass.range(0, ties_cnt, 1, unroll=1):
                if _lds64(keys_buf + jj * 8) > my_k:
                    gt = gt + Int32(1)
            if gt == take_cnt - Int32(1):
                _sts64(wmin, my_k)
    cute.arch.barrier()
    return _lds64(wmin)


@cute.jit
def _scan_2048_1copy_512t(hist: Int32, wcnt: Int32, bc: Int32, remaining: Int32, warp, lane, t):
    """512-thread scan of 1-copy 2048-bin histogram (4 bins/thread) + inline clear."""
    a0, a1, a2, a3 = _lds_v4(hist + (t * 4) * 4)
    _sts_v4_zero(hist + (t * 4) * 4)
    s = a0 + a1 + a2 + a3
    ws = _warp_sum_s32(s)
    if lane == 0:
        _sts32(wcnt + warp * 4, ws)
    cute.arch.barrier()
    wval = Int32(0)
    if lane < 16:
        wval = _lds32(wcnt + lane * 4)
    wsuf = _warp_suffix_sum(wval)
    wstar = _top_bit(_ballot(Int32(wsuf >= remaining)))
    above_w = _shfl_idx32(wsuf - wval, wstar)
    if warp == wstar:
        rem_w = remaining - above_w
        lsuf = _warp_suffix_sum(s)
        lb = _top_bit(_ballot(Int32(lsuf >= rem_w)))
        if lane == lb:
            run = above_w + (lsuf - s)
            bstar = Int32(0)
            above = Int32(0)
            cnt = Int32(0)
            found = Int32(0)
            vals4 = (a0, a1, a2, a3)
            for q in cutlass.range_constexpr(4):
                qq = 3 - q
                if found == 0:
                    if run + vals4[qq] >= remaining:
                        bstar = t * 4 + qq
                        above = run
                        cnt = vals4[qq]
                        found = Int32(1)
                    else:
                        run = run + vals4[qq]
            _sts32(bc, bstar)
            _sts32(bc + 4, above)
            _sts32(bc + 8, cnt)
    cute.arch.barrier()


@cute.jit
def _scan_4096_1copy_1024t(hist: Int32, wcnt: Int32, bc: Int32, remaining: Int32, warp, lane, t):
    """1024-thread scan of 1-copy 4096-bin histogram (4 bins/thread) + inline clear."""
    a0, a1, a2, a3 = _lds_v4(hist + (t * 4) * 4)
    _sts_v4_zero(hist + (t * 4) * 4)
    s = a0 + a1 + a2 + a3
    ws = _warp_sum_s32(s)
    if lane == 0:
        _sts32(wcnt + warp * 4, ws)
    cute.arch.barrier()
    wval = _lds32(wcnt + lane * 4)
    wsuf = _warp_suffix_sum(wval)
    wstar = _top_bit(_ballot(Int32(wsuf >= remaining)))
    above_w = _shfl_idx32(wsuf - wval, wstar)
    if warp == wstar:
        rem_w = remaining - above_w
        lsuf = _warp_suffix_sum(s)
        lb = _top_bit(_ballot(Int32(lsuf >= rem_w)))
        if lane == lb:
            run = above_w + (lsuf - s)
            bstar = Int32(0)
            above = Int32(0)
            cnt = Int32(0)
            found = Int32(0)
            vals4 = (a0, a1, a2, a3)
            for q in cutlass.range_constexpr(4):
                qq = 3 - q
                if found == 0:
                    if run + vals4[qq] >= remaining:
                        bstar = t * 4 + qq
                        above = run
                        cnt = vals4[qq]
                        found = Int32(1)
                    else:
                        run = run + vals4[qq]
            _sts32(bc, bstar)
            _sts32(bc + 4, above)
            _sts32(bc + 8, cnt)
    cute.arch.barrier()


@cute.jit
def _scan_bins(hist: Int32, lane, remaining: Int32):
    """Warp-wide: (b*, keys above b*, keys in b*) of a 256-bin histogram, b* holding the ``remaining``-th largest key
    counting from the top bin."""
    hs = []
    for q in cutlass.range_constexpr(8):
        hs.append(_lds32(hist + (lane * 8 + q) * 4))
    s = hs[0]
    for q in cutlass.range_constexpr(1, 8):
        s = s + hs[q]
    suf = _warp_suffix_sum(s)
    lb = _top_bit(_ballot(Int32(suf >= remaining)))
    bstar = Int32(0)
    above = Int32(0)
    cnt = Int32(0)
    if lane == lb:
        run = suf - s
        found = Int32(0)
        for q in cutlass.range_constexpr(8):
            qq = 7 - q
            if found == 0:
                if run + hs[qq] >= remaining:
                    bstar = lane * 8 + qq
                    above = run
                    cnt = hs[qq]
                    found = Int32(1)
                else:
                    run = run + hs[qq]
    bstar = _shfl_idx32(bstar, lb)
    above = _shfl_idx32(above, lb)
    cnt = _shfl_idx32(cnt, lb)
    return bstar, above, cnt


@cute.jit
def _emit_warp(sel: Int32, key: Int64, token: Int32, lane, ctr: Int32, orow: Int64):
    """Write ``token`` of every lane with ``sel`` to the next free slots of the output row (one shared atomic per
    warp)."""
    bal = _ballot(sel)
    pos0 = Int32(0)
    if bal != 0:
        lead = _low_bit(bal)
        if lane == lead:
            pos0 = _atom_shared_add(ctr, _popc(bal))
        pos0 = _shfl_idx32(pos0, lead)
    if sel != 0:
        _stg32(orow + Int64(pos0 + _popc(bal & _lanemask_lt())) * 4, token)


@cute.jit
def _emit_warp_smem(sel: Int32, token: Int32, lane, ctr: Int32, win_toks: Int32):
    """Write ``token`` of every lane with ``sel`` to the next free slots of SMEM ``win_toks``."""
    bal = _ballot(sel)
    pos0 = Int32(0)
    if bal != 0:
        lead = _low_bit(bal)
        if lane == lead:
            pos0 = _atom_shared_add(ctr, _popc(bal))
        pos0 = _shfl_idx32(pos0, lead)
    if sel != 0:
        pos = pos0 + _popc(bal & _lanemask_lt())
        if pos < TOPK:
            _sts32(win_toks + pos * 4, token)


@cute.jit
def _scan_2048_1024t_and_clear(
    hist: Int32, wcnt: Int32, bc: Int32, remaining: Int32, warp, lane, t
):
    """1024-thread scan of 2048-bin histogram (2 bins/thread) + inline clear."""
    a0, a1 = _lds_v2(hist + (t * 2) * 4)
    _sts_v2_zero(hist + (t * 2) * 4)
    s = a0 + a1
    ws = _warp_sum_s32(s)
    if lane == 0:
        _sts32(wcnt + warp * 4, ws)
    cute.arch.barrier()
    wval = _lds32(wcnt + lane * 4)
    wsuf = _warp_suffix_sum(wval)
    wstar = _top_bit(_ballot(Int32(wsuf >= remaining)))
    above_w = _shfl_idx32(wsuf - wval, wstar)
    if warp == wstar:
        rem_w = remaining - above_w
        lsuf = _warp_suffix_sum(s)
        lb = _top_bit(_ballot(Int32(lsuf >= rem_w)))
        if lane == lb:
            run = above_w + (lsuf - s)
            bstar = t * 2
            above = run + a1
            cnt = a0
            if run + a1 >= remaining:
                bstar = t * 2 + 1
                above = run
                cnt = a1
            _sts32(bc, bstar)
            _sts32(bc + 4, above)
            _sts32(bc + 8, cnt)
    cute.arch.barrier()


@cute.jit
def _scan_1024_1024t_and_clear(
    hist: Int32, wcnt: Int32, bc: Int32, remaining: Int32, warp, lane, t
):
    """1024-thread scan of 1024-bin histogram (1 bin/thread) + inline clear."""
    s = _lds32(hist + t * 4)
    _sts32(hist + t * 4, Int32(0))
    ws = _warp_sum_s32(s)
    if lane == 0:
        _sts32(wcnt + warp * 4, ws)
    cute.arch.barrier()
    wval = _lds32(wcnt + lane * 4)
    wsuf = _warp_suffix_sum(wval)
    wstar = _top_bit(_ballot(Int32(wsuf >= remaining)))
    above_w = _shfl_idx32(wsuf - wval, wstar)
    if warp == wstar:
        rem_w = remaining - above_w
        lsuf = _warp_suffix_sum(s)
        lb = _top_bit(_ballot(Int32(lsuf >= rem_w)))
        if lane == lb:
            _sts32(bc, t)
            _sts32(bc + 4, above_w + (lsuf - s))
            _sts32(bc + 8, s)
    cute.arch.barrier()


@cute.jit
def _scan_256_and_clear(hist: Int32, bc: Int32, remaining: Int32, warp, lane):
    """Single-warp scan of 256-bin histogram + inline clear."""
    if warp == 0:
        bstar, above, cnt = _scan_bins(hist, lane, remaining)
        _sts_v4_zero(hist + (lane * 8) * 4)
        _sts_v4_zero(hist + (lane * 8 + 4) * 4)
        if lane == 0:
            _sts32(bc, bstar)
            _sts32(bc + 4, above)
            _sts32(bc + 8, cnt)
    cute.arch.barrier()


def _build_bitonic_512t_stages():
    """Bitonic sort stages (k=8..2048, j>=4) for 512 threads x 4 elements/thread (10 SMEM barriers)."""
    out = []
    nsm = 0
    for kp in range(3, 12):
        kk = 1 << kp
        j_list = []
        for jp in range(kp - 1, 1, -1):
            jj = 1 << jp
            sb_idx = nsm % 2
            if jj >= 128:
                nsm += 1
            j_list.append((jj, sb_idx))
        out.append((kk, tuple(j_list)))
    assert nsm == 10
    return tuple(out)


def _build_bitonic_1024t_stages():
    """Bitonic sort stages (k=4..2048, j>=2) for 1024 threads x 2 elements/thread (15 SMEM barriers)."""
    out = []
    nsm = 0
    for kp in range(2, 12):
        kk = 1 << kp
        j_list = []
        for jp in range(kp - 1, 0, -1):
            jj = 1 << jp
            sb_idx = nsm % 2
            if jj >= 64:
                nsm += 1
            j_list.append((jj, sb_idx))
        out.append((kk, tuple(j_list)))
    assert nsm == 15
    return tuple(out)


_BITONIC_512T_STAGES = _build_bitonic_512t_stages()
_BITONIC_1024T_STAGES = _build_bitonic_1024t_stages()


@cute.jit
def _bitonic_sort_2048_512t(v0: Int32, v1: Int32, v2: Int32, v3: Int32, sa: Int32, sb: Int32, t):
    """Ascending O(2048) bitonic sort for 512 threads x 4 Int32s/thread using 16 KiB ping-pong SMEM."""
    v0, v1, v2, v3 = _bitonic_k2_k4_init(v0, v1, v2, v3, Int32((t & Int32(1)) == 0))
    for ki in cutlass.range_constexpr(len(_BITONIC_512T_STAGES)):
        kk, j_list = _BITONIC_512T_STAGES[ki]
        if cutlass.const_expr(kk == TOPK):
            asc = Int32(1)
        else:
            asc = Int32((t & Int32(kk // 4)) == 0)
        for ji in cutlass.range_constexpr(len(j_list)):
            jj, sb_idx = j_list[ji]
            d = jj // 4
            keep_min = Int32(Int32((t & Int32(d)) == 0) == asc)
            if cutlass.const_expr(jj <= 64):
                v0, v1, v2, v3 = _bitonic_shfl_x4(v0, v1, v2, v3, d, keep_min)
            else:
                sbase = sa if sb_idx == 0 else sb
                _sts_v4(sbase + t * 16, v0, v1, v2, v3)
                cute.arch.barrier()
                o0, o1, o2, o3 = _lds_v4(sbase + (t ^ Int32(d)) * 16)
                v0, v1, v2, v3 = _minmax_sel_x4(v0, v1, v2, v3, o0, o1, o2, o3, keep_min)
        v0, v1, v2, v3 = _bitonic_j2_j1_x4(v0, v1, v2, v3, asc)
    return v0, v1, v2, v3


@cute.jit
def _bitonic_sort_2048_1024t(v0: Int32, v1: Int32, sa: Int32, sb: Int32, t):
    """Ascending O(2048) bitonic sort for 1024 threads x 2 Int32s/thread using 16 KiB ping-pong SMEM."""
    v0, v1 = _bitonic_j1_x2(v0, v1, Int32((t & Int32(1)) == 0))
    for ki in cutlass.range_constexpr(len(_BITONIC_1024T_STAGES)):
        kk, j_list = _BITONIC_1024T_STAGES[ki]
        if cutlass.const_expr(kk == TOPK):
            asc = Int32(1)
        else:
            asc = Int32((t & Int32(kk // 2)) == 0)
        for ji in cutlass.range_constexpr(len(j_list)):
            jj, sb_idx = j_list[ji]
            d = jj // 2
            keep_min = Int32(Int32((t & Int32(d)) == 0) == asc)
            if cutlass.const_expr(jj <= 32):
                v0, v1 = _bitonic_shfl_x2(v0, v1, d, keep_min)
            else:
                sbase = sa if sb_idx == 0 else sb
                _sts_v2(sbase + t * 8, v0, v1)
                cute.arch.barrier()
                o0, o1 = _lds_v2(sbase + (t ^ Int32(d)) * 8)
                v0, v1 = _minmax_sel_x2(v0, v1, o0, o1, keep_min)
        v0, v1 = _bitonic_j1_x2(v0, v1, asc)
    return v0, v1


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


class KeyShardLadderKernel:
    """Sorts each row's local list descending, keeps it and sends the ladder (see the module docstring)."""

    def __init__(self, world: int, local_k: int, mcast: bool):
        self.W, self.L, self.mcast = world, local_k, mcast
        self.threads = local_k // 2
        self.Q = _ladder_step(world)
        # (k, j, shared buffer) of every bitonic stage over pairs held by one thread; a stage with j >= 64 exchanges
        # through shared memory (two buffers, alternating).
        self.stages = []
        nsm = 0
        kk = 2
        while kk <= local_k:
            jj = kk // 2
            while jj >= 1:
                self.stages.append((kk, jj, nsm % 2))
                if jj >= 64:
                    nsm += 1
                jj //= 2
            kk *= 2

        @cute.struct
        class Smem:
            xa: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, local_k], 16]
            xb: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, local_k], 16]
            lad: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, P], 16]

        self.smem = Smem

    @cute.jit
    def __call__(
        self,
        rows: Int32,
        topk: Int64,
        scores: Int64,
        score_stride: Int32,
        sorted_out: Int64,
        kv_lens: Int64,
        next_n: Int32,
        ws_mc: Int64,
        peers: Int64,
        lad_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk,
            scores,
            score_stride,
            sorted_out,
            kv_lens,
            next_n,
            ws_mc,
            peers,
            lad_off,
            state,
            rows_max,
            rank,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        topk: Int64,
        scores: Int64,
        score_stride: Int32,
        sorted_out: Int64,
        kv_lens: Int64,
        next_n: Int32,
        ws_mc: Int64,
        peers: Int64,
        lad_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
    ):
        W, L = self.W, self.L
        t, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        st = utils.SmemAllocator().allocate(self.smem)
        xa = st.xa.data_ptr().toint()
        xb = st.xb.data_ptr().toint()
        lad = st.lad.data_ptr().toint()
        _lam.griddepcontrol_wait()
        buf = (_ldv32(state) + 1) & 1
        n_row = _row_len(kv_lens, next_n, r)
        _lam.griddepcontrol_launch_dependents()
        if n_row > TOPK:
            nl = _local_count(n_row, rank, W)
            if nl > L:
                nl = Int32(L)
            i0, i1 = _ldg_v2(topk + (Int64(r) * L + Int64(2 * t)) * 4)
            k0 = Int64(_MIN64)
            k1 = Int64(_MIN64)
            srow = scores + Int64(r) * Int64(score_stride) * 4
            if i0 >= 0:
                k0 = _mkkey(_ldg32(srow + Int64(i0) * 4), _token(i0, rank, W))
            if i1 >= 0:
                k1 = _mkkey(_ldg32(srow + Int64(i1) * 4), _token(i1, rank, W))
            # Bitonic sort, descending; thread t holds positions 2t and 2t + 1.
            for si in cutlass.range_constexpr(len(self.stages)):
                kk, jj, sbuf = self.stages[si]
                desc = Int32(((2 * t) & kk) == 0)
                if cutlass.const_expr(jj == 1):
                    hi = _max64(k0, k1)
                    lo = _min64(k0, k1)
                    k0 = _sel64(desc, hi, lo)
                    k1 = _sel64(desc, lo, hi)
                else:
                    keep_max = Int32(Int32((t & (jj // 2)) == 0) == desc)
                    o0 = Int64(0)
                    o1 = Int64(0)
                    if cutlass.const_expr(jj <= 32):
                        o0 = _shfl_xor64(k0, Int32(jj // 2))
                        o1 = _shfl_xor64(k1, Int32(jj // 2))
                    else:
                        sbase = xa if sbuf == 0 else xb
                        _sts64(sbase + (2 * t) * 8, k0)
                        _sts64(sbase + (2 * t + 1) * 8, k1)
                        cute.arch.barrier()
                        o0 = _lds64(sbase + ((2 * t) ^ jj) * 8)
                        o1 = _lds64(sbase + ((2 * t + 1) ^ jj) * 8)
                    k0 = _sel64(keep_max, _max64(k0, o0), _min64(k0, o0))
                    k1 = _sel64(keep_max, _max64(k1, o1), _min64(k1, o1))
            a0, b0 = _split(k0)
            a1, b1 = _split(k1)
            _lam.st_v4(sorted_out + (Int64(r) * L + Int64(2 * t)) * 8, a0, b0, a1, b1)
            if t < P:
                _sts64(lad + t * 8, Int64(_ABSENT))
            cute.arch.barrier()
            for j in cutlass.range_constexpr(P - 1):
                pos = min(L, (j + 1) * self.Q) - 1
                if t == pos // 2:
                    if pos < nl:
                        _sts64(lad + j * 8, k1 if pos % 2 else k0)
            last = nl - 1
            if t == (last >> 1):
                _sts64(lad + (P - 1) * 8, _sel64(last & 1, k1, k0))
            cute.arch.barrier()
            if t < P // 2:
                c0, d0 = _split(_lds64(lad + (2 * t) * 8))
                c1, d1 = _split(_lds64(lad + (2 * t + 1) * 8))
                off = (
                    lad_off
                    + (
                        (Int64(buf) * Int64(rows_max) + Int64(r)) * W * P
                        + Int64(rank) * P
                        + Int64(2 * t)
                    )
                    * 8
                )
                _send_v4(self.mcast, W, ws_mc, peers, off, c0, d0, c1, d1)


class KeyShardPushKernel:
    """Waits for every rank's ladder, takes the bound T and sends this rank's keys >= T and its header."""

    def __init__(self, world: int, local_k: int, mcast: bool):
        self.W, self.L, self.mcast = world, local_k, mcast
        self.threads = max(256, local_k // 2, min(1024, 2 * world * P))
        self.Q = _ladder_step(world)
        # Threads per candidate bound (each counts the ladders of world / tpc ranks).
        self.tpc = max(1, min(self.threads // (world * P), world))

        @cute.struct
        class Smem:
            lad: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, world * P], 16]
            wbest: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            nl: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            wcnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]

        self.smem = Smem

    @cute.jit
    def __call__(
        self,
        rows: Int32,
        sorted_in: Int64,
        kv_lens: Int64,
        next_n: Int32,
        ws_local: Int64,
        ws_mc: Int64,
        peers: Int64,
        lad_off: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        max_spin: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            sorted_in,
            kv_lens,
            next_n,
            ws_local,
            ws_mc,
            peers,
            lad_off,
            hdr_off,
            cand_off,
            state,
            rows_max,
            rank,
            max_spin,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        sorted_in: Int64,
        kv_lens: Int64,
        next_n: Int32,
        ws_local: Int64,
        ws_mc: Int64,
        peers: Int64,
        lad_off: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        max_spin: Int32,
    ):
        W, L, Q, tpc = self.W, self.L, self.Q, self.tpc
        nthr = self.threads
        t, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        st = utils.SmemAllocator().allocate(self.smem)
        lad = st.lad.data_ptr().toint()
        wbest = st.wbest.data_ptr().toint()
        nls = st.nl.data_ptr().toint()
        wcnt = st.wcnt.data_ptr().toint()
        _lam.griddepcontrol_wait()
        buf = (_ldv32(state) + 1) & 1
        n_row = _row_len(kv_lens, next_n, r)
        _lam.griddepcontrol_launch_dependents()
        if n_row > TOPK:
            rb = Int64(buf) * Int64(rows_max) + Int64(r)
            row_lad = ws_local + lad_off + rb * W * P * 8
            for q in cutlass.range(t, W * P // 2, nthr, unroll=1):
                w4 = _poll_v4(row_lad + Int64(q) * 16, Int32(1), max_spin, state)
                _sts64(lad + (2 * q) * 8, _join(w4[0], w4[1]))
                _sts64(lad + (2 * q + 1) * 8, _join(w4[2], w4[3]))
            if t < W:
                c = _local_count(n_row, t, W)
                if c > L:
                    c = Int32(L)
                _sts32(nls + t * 4, c)
            cute.arch.barrier()
            # Candidate bound: ladder entry t // tpc, if it is a real entry with sum_w count_w >= K.
            cand = t // tpc
            part = t - cand * tpc
            live = Int32(cand < W * P)
            if cand >= W * P:
                cand = Int32(W * P - 1)
            wc = cand // P
            jc = cand - wc * P
            nlc = _lds32(nls + wc * 4)
            tjc = (jc + 1) * Q
            if tjc > L:
                tjc = Int32(L)
            valid = Int32(tjc <= nlc)
            if jc == P - 1:
                valid = Int32(nlc >= 1)
            v = _lds64(lad + cand * 8)
            lc = Int32(0)
            for ww in cutlass.range_constexpr(W // tpc):
                w = part + ww * tpc
                nlw = _lds32(nls + w * 4)
                cnt = Int32(0)
                for j in cutlass.range_constexpr(P):
                    x = _lds64(lad + (w * P + j) * 8)
                    if x >= v:
                        if cutlass.const_expr(j < P - 1):
                            if min(L, (j + 1) * Q) <= nlw:
                                cnt = Int32(min(L, (j + 1) * Q))
                        else:
                            cnt = nlw
                lc = lc + cnt
            for o in cutlass.range_constexpr(5):
                if cutlass.const_expr((1 << o) < tpc):
                    lc = lc + _shfl_xor32(lc, Int32(1 << o))
            best = Int64(_MIN64)
            if valid * live != 0:
                if lc >= TOPK:
                    best = v
            for o in cutlass.range_constexpr(5):
                best = _max64(best, _shfl_xor64(best, Int32(16 >> o)))
            if lane == 0:
                _sts64(wbest + warp * 8, best)
            cute.arch.barrier()
            bound = _lds64(wbest)
            for w in cutlass.range_constexpr(1, nthr // 32):
                bound = _max64(bound, _lds64(wbest + w * 8))
            # This rank's keys >= T: a prefix of its sorted list.
            s0 = Int32(0)
            s1 = Int32(0)
            row_sorted = sorted_in + Int64(r) * L * 8
            if 2 * t < L:
                k0 = _ldg64(row_sorted + Int64(2 * t) * 8)
                k1 = _ldg64(row_sorted + Int64(2 * t + 1) * 8)
                s0 = Int32(k0 >= bound) * Int32(k0 > Int64(_MIN64))
                s1 = Int32(k1 >= bound) * Int32(k1 > Int64(_MIN64))
                if s0 != 0:
                    a0, b0 = _split(k0)
                    a1, b1 = _split(k1)
                    if s1 == 0:
                        a1 = Int32(SENTINEL)
                        b1 = Int32(SENTINEL)
                    off = cand_off + ((rb * W + Int64(rank)) * L + Int64(2 * t)) * 8
                    _send_v4(self.mcast, W, ws_mc, peers, off, a0, b0, a1, b1)
            sent = _popc(_ballot(s0)) + _popc(_ballot(s1))
            if lane == 0:
                _sts32(wcnt + warp * 4, sent)
            cute.arch.barrier()
            if t == 0:
                total = Int32(0)
                for w in cutlass.range_constexpr(nthr // 32):
                    total = total + _lds32(wcnt + w * 4)
                complete = Int32(2)
                bound_hi = Int32(1)
                min_lo, min_hi = _split(_ldg64(row_sorted + Int64(L - 1) * 8))
                if _local_count(n_row, rank, W) > L:
                    complete = Int32(1)
                    bound_hi = min_hi
                off = hdr_off + (rb * W + Int64(rank)) * 16
                _send_v4(self.mcast, W, ws_mc, peers, off, total + 1, complete, bound_hi, Int32(1))


@cute.jit
def _append_bounded_rescue_key(
    key: Int64, eligible: Int32, lane, count, keys, capacity: cutlass.Constexpr
):
    """Compact a warp to shared memory. The count also records keys beyond its capacity."""
    mask = _ballot(eligible)
    if mask != 0:
        first = _low_bit(mask)
        at = Int32(0)
        if lane == first:
            at = _atom_shared_add(count, _popc(mask))
        at = _shfl_idx32(at, first)
        if eligible != 0:
            index = at + _popc(mask & _lanemask_lt())
            if index < capacity:
                _sts64(keys + index * 8, key)


@cute.jit
def _gather_missing_shard_scores(
    n_row,
    row,
    fail_mask,
    minimum,
    peers,
    scores_off,
    score_stride,
    keys,
    ctr,
    t,
    lane,
    world: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    capacity: cutlass.Constexpr,
    paired_reads: cutlass.Constexpr,
):
    """Every omitted winner is on an uncertified shard and is at least the received K-th score."""
    for source in cutlass.range(0, world, 1, unroll=1):
        if (_ushr32(fail_mask, source) & Int32(1)) != 0:
            n = _local_count(n_row, source, world)
            srow = (
                _lam.ld_nc_u64(peers + Int64(source) * 8)
                + scores_off
                + Int64(row) * Int64(score_stride) * 4
            )
            n4 = n >> Int32(2)
            if cutlass.const_expr(paired_reads):
                for base in cutlass.range(0, n4, 2 * threads, unroll=1):
                    # Once the reservoir overflows, the full-row selector supplies the result.
                    observed = Int32(0)
                    if lane == 0:
                        observed = _atom_shared_add(ctr, Int32(0))
                    if _shfl_idx32(observed, Int32(0)) <= capacity:
                        packets = []
                        for group in cutlass.range_constexpr(2):
                            vi = base + group * threads + t
                            packets.append(_ldcg_v4_pred(srow + Int64(vi) * 16, Int32(vi < n4)))
                        for group in cutlass.range_constexpr(2):
                            vi = base + group * threads + t
                            token = _token(vi * 4, source, world)
                            for i in cutlass.range_constexpr(4):
                                candidate = _mkkey(packets[group][i], token + i)
                                _append_bounded_rescue_key(
                                    candidate,
                                    Int32((vi < n4) & (candidate >= minimum)),
                                    lane,
                                    ctr,
                                    keys,
                                    capacity,
                                )
            else:
                for base in cutlass.range(0, n4, threads, unroll=1):
                    vi = base + t
                    data = _ldcg_v4_pred(srow + Int64(vi) * 16, Int32(vi < n4))
                    token = _token(vi * Int32(4), source, world)
                    for i in cutlass.range_constexpr(4):
                        k = _mkkey(data[i], token + i)
                        _append_bounded_rescue_key(
                            k, Int32((vi < n4) & (k >= minimum)), lane, ctr, keys, capacity
                        )
            tail = n4 * 4 + t
            k = Int64(_MIN64)
            if tail < n:
                k = _mkkey(_ldcg32(srow + Int64(tail) * 4), _token(tail, source, world))
            _append_bounded_rescue_key(
                k, Int32((tail < n) & (k >= minimum)), lane, ctr, keys, capacity
            )


@cute.jit
def _select_shared_topk(
    n_keys: Int32, keys: Int32, hist: Int32, bc: Int32, warp, lane, t, nthr: cutlass.Constexpr
):
    """Threshold key of the K largest of the ``n_keys`` keys in shared memory (MSB radix select)."""
    remaining = Int32(TOPK)
    prefix = Int64(0)
    done = Int32(0)
    for ps in cutlass.range_constexpr(8):
        if done == 0:
            sh = 56 - 8 * ps
            if t < 256:
                _sts32(hist + t * 4, Int32(0))
            cute.arch.barrier()
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                u = _lds64(keys + i * 8) ^ Int64(_MIN64)
                if cutlass.const_expr(ps == 0):
                    _red_shared_add(hist + _byte(u, Int32(sh)) * 4, Int32(1))
                else:
                    if _shr64(u, Int32(sh + 8)) == _shr64(prefix, Int32(sh + 8)):
                        _red_shared_add(hist + _byte(u, Int32(sh)) * 4, Int32(1))
            cute.arch.barrier()
            if warp == 0:
                bstar, above, cnt = _scan_bins(hist, lane, remaining)
                if lane == 0:
                    _sts32(bc, bstar)
                    _sts32(bc + 4, above)
                    _sts32(bc + 8, cnt)
            cute.arch.barrier()
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            prefix = prefix | _shl64(Int64(bstar), Int32(sh))
            if cnt == remaining:
                done = Int32(1)
    return prefix ^ Int64(_MIN64)


class KeyShardMergeKernel:
    """Waits for every rank's header and keys, writes the row's K largest keys' tokens (with the certificate and the
    exact fallback) and re-arms what it read."""

    def __init__(self, world: int, local_k: int):
        self.W, self.L = world, local_k
        self.threads = MERGE_THREADS
        cap = world * local_k

        @cute.struct
        class Smem:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, cap], 16]
            hist: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 256], 16]
            hc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            hinc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            hb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            bc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            wmin: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            ctr: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        self.smem = Smem

    @cute.jit
    def __call__(
        self,
        rows: Int32,
        out: Int64,
        out_stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        ws_local: Int64,
        peers: Int64,
        lad_off: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        scores_off: Int64,
        score_stride: Int32,
        state: Int64,
        rows_max: Int32,
        max_spin: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            rows,
            out,
            out_stride,
            kv_lens,
            next_n,
            ws_local,
            peers,
            lad_off,
            hdr_off,
            cand_off,
            scores_off,
            score_stride,
            state,
            rows_max,
            max_spin,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        rows: Int32,
        out: Int64,
        out_stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        ws_local: Int64,
        peers: Int64,
        lad_off: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        scores_off: Int64,
        score_stride: Int32,
        state: Int64,
        rows_max: Int32,
        max_spin: Int32,
    ):
        W, L = self.W, self.L
        nthr = self.threads
        t, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        st = utils.SmemAllocator().allocate(self.smem)
        keys = st.keys.data_ptr().toint()
        hist = st.hist.data_ptr().toint()
        hcs = st.hc.data_ptr().toint()
        hincs = st.hinc.data_ptr().toint()
        hbs = st.hb.data_ptr().toint()
        bc = st.bc.data_ptr().toint()
        wmin = st.wmin.data_ptr().toint()
        ctr = st.ctr.data_ptr().toint()
        # The push launch of this rank has completed: its ladder reads are done before this CTA re-arms them.
        _lam.griddepcontrol_wait()
        buf = (_ldv32(state) + 1) & 1
        n_row = _row_len(kv_lens, next_n, r)
        _lam.griddepcontrol_launch_dependents()
        orow = out + Int64(r) * Int64(out_stride) * 4
        if n_row <= TOPK:
            for i in cutlass.range(t, TOPK, nthr, unroll=1):
                v = Int32(-1)
                if i < n_row:
                    v = i
                _stg32(orow + Int64(i) * 4, v)
        else:
            rb = Int64(buf) * Int64(rows_max) + Int64(r)
            if t < W:
                ha = ws_local + hdr_off + (rb * W + Int64(t)) * 16
                h = _poll_v4(ha, Int32(1), max_spin, state)
                _sts32(hcs + t * 4, h[0] - 1)
                _sts32(hincs + t * 4, h[1])
                _sts32(hbs + t * 4, h[2])
                _lam.st_sentinel_v4(ha)
            if t == 0:
                _sts32(ctr, Int32(0))
            cute.arch.barrier()
            counts = []
            offs = []
            poffs = []
            n_keys = Int32(0)
            n_pairs = Int32(0)
            for w in cutlass.range_constexpr(W):
                c = _lds32(hcs + w * 4)
                counts.append(c)
                offs.append(n_keys)
                poffs.append(n_pairs)
                n_keys = n_keys + c
                n_pairs = n_pairs + (c + 1) // 2
            # Every rank's keys (pairs of slots), re-armed once read.
            for p in cutlass.range(t, n_pairs, nthr, unroll=1):
                src = Int32(0)
                pfirst = Int32(0)
                kfirst = Int32(0)
                cnt = Int32(0)
                for w in cutlass.range_constexpr(W):
                    if p >= poffs[w]:
                        src = Int32(w)
                        pfirst = poffs[w]
                        kfirst = offs[w]
                        cnt = counts[w]
                m = p - pfirst
                second = Int32(2 * m + 1 < cnt)
                a = ws_local + cand_off + ((rb * W + Int64(src)) * L + Int64(2 * m)) * 8
                v4 = _poll_v4(a, second, max_spin, state)
                _sts64(keys + (kfirst + 2 * m) * 8, _join(v4[0], v4[1]))
                if second != 0:
                    _sts64(keys + (kfirst + 2 * m + 1) * 8, _join(v4[2], v4[3]))
                _lam.st_sentinel_v4(a)
            row_lad = ws_local + lad_off + rb * W * P * 8
            for q in cutlass.range(t, W * P // 2, nthr, unroll=1):
                _lam.st_sentinel_v4(row_lad + Int64(q) * 16)
            cute.arch.barrier()
            thr = _select_shared_topk(n_keys, keys, hist, bc, warp, lane, t, self.threads)
            # Smallest selected key: the certificate compares its score with the incomplete lists' smallest scores.
            kmin = Int64(_MAX64)
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k >= thr:
                    kmin = _min64(kmin, k)
            for o in cutlass.range_constexpr(5):
                kmin = _min64(kmin, _shfl_xor64(kmin, Int32(16 >> o)))
            if lane == 0:
                _sts64(wmin + warp * 8, kmin)
            cute.arch.barrier()
            kmin = _lds64(wmin)
            for w in cutlass.range_constexpr(1, nthr // 32):
                kmin = _min64(kmin, _lds64(wmin + w * 8))
            kmin_lo, kmin_hi = _split(kmin)
            fail = Int32(0)
            for w in cutlass.range_constexpr(W):
                if _lds32(hincs + w * 4) == 1:
                    if _lds32(hbs + w * 4) >= kmin_hi:
                        fail = Int32(1)
            if fail == 0:
                for base in cutlass.range(0, n_keys, nthr, unroll=1):
                    i = base + t
                    k = Int64(_MIN64)
                    if i < n_keys:
                        k = _lds64(keys + i * 8)
                    lo, hi = _split(k)
                    _emit_warp(Int32(k >= thr), k, lo ^ Int32(-1), lane, ctr, orow)
            else:
                if t == 0:
                    _lam.atom_add_relaxed_u32(state + Int64(8), Int32(1))
                self._fallback(
                    n_row, r, orow, peers, scores_off, score_stride, hist, bc, ctr, warp, lane, t
                )
            cute.arch.barrier()
            n_out = _lds32(ctr)
            for i in cutlass.range(t, TOPK, nthr, unroll=1):
                if i >= n_out:
                    _stg32(orow + Int64(i) * 4, Int32(-1))
        # The last CTA advances the call counter (every CTA of the launch has read it).
        if t == 0:
            old = _lam.atom_add_acq_rel_u32(state + Int64(4), Int32(1))
            if old == rows - 1:
                _lam.st_u32(state + Int64(4), Int32(0))
                _lam.red_release_add(state, Int32(1))

    @cute.jit
    def _fallback(
        self, n_row, r, orow, peers, scores_off, score_stride, hist, bc, ctr, warp, lane, t
    ):
        """Exact Top-K of the row from every rank's local scores, read through the peer mappings."""
        W = self.W
        nthr = self.threads
        remaining = Int32(TOPK)
        prefix = Int64(0)
        done = Int32(0)
        for ps in cutlass.range_constexpr(8):
            if done == 0:
                sh = 56 - 8 * ps
                if t < 256:
                    _sts32(hist + t * 4, Int32(0))
                cute.arch.barrier()
                for w in cutlass.range_constexpr(W):
                    nw = _local_count(n_row, w, W)
                    srow = (
                        _lam.ld_nc_u64(peers + Int64(w * 8))
                        + scores_off
                        + Int64(r) * Int64(score_stride) * 4
                    )
                    for i in cutlass.range(t, nw, nthr, unroll=1):
                        u = _mkkey(_ldv32(srow + Int64(i) * 4), _token(i, w, W)) ^ Int64(_MIN64)
                        if cutlass.const_expr(ps == 0):
                            _red_shared_add(hist + _byte(u, Int32(sh)) * 4, Int32(1))
                        else:
                            if _shr64(u, Int32(sh + 8)) == _shr64(prefix, Int32(sh + 8)):
                                _red_shared_add(hist + _byte(u, Int32(sh)) * 4, Int32(1))
                cute.arch.barrier()
                if warp == 0:
                    bstar, above, cnt = _scan_bins(hist, lane, remaining)
                    if lane == 0:
                        _sts32(bc, bstar)
                        _sts32(bc + 4, above)
                        _sts32(bc + 8, cnt)
                cute.arch.barrier()
                bstar = _lds32(bc)
                above = _lds32(bc + 4)
                cnt = _lds32(bc + 8)
                remaining = remaining - above
                prefix = prefix | _shl64(Int64(bstar), Int32(sh))
                if cnt == remaining:
                    done = Int32(1)
        thr = prefix ^ Int64(_MIN64)
        for w in cutlass.range_constexpr(W):
            nw = _local_count(n_row, w, W)
            srow = (
                _lam.ld_nc_u64(peers + Int64(w * 8))
                + scores_off
                + Int64(r) * Int64(score_stride) * 4
            )
            for base in cutlass.range(0, nw, nthr, unroll=1):
                i = base + t
                k = Int64(_MIN64)
                if i < nw:
                    k = _mkkey(_ldv32(srow + Int64(i) * 4), _token(i, w, W))
                _emit_warp(Int32(k >= thr), k, _token(i, w, W), lane, ctr, orow)


KeyShardMergeKernel.kernel.set_name_prefix(
    KeyShardMergeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dsl_user_op
def _warp_total(v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip)],
            "redux.sync.add.s32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _crossing_2048(hist, wcnt, bc, remaining, warp, lane, t):
    """Find the crossing in all warps at once using their local suffixes and warp totals."""
    a, b, c, d = _lds_v4(hist + t * 16)
    _sts_v4_zero(hist + t * 16)
    total = a + b + c + d
    suffix = _warp_suffix_sum(total)
    if lane == 0:
        _sts32(wcnt + warp * 4, suffix)
    cute.arch.barrier()
    part = Int32(0)
    if (lane > warp) & (lane < 16):
        part = _lds32(wcnt + lane * 4)
    above = _warp_total(part) + suffix - total
    need = remaining - above
    if (need > 0) & (need <= total):
        # Count from high bins to low. A zero-count bin cannot own the crossing.
        offset = Int32(need <= d) + Int32(need <= d + c) + Int32(need <= d + c + b)
        prior = d * Int32(need > d) + c * Int32(need > d + c) + b * Int32(need > d + c + b)
        count = (
            a * Int32(offset == 0)
            + b * Int32(offset == 1)
            + c * Int32(offset == 2)
            + d * Int32(offset == 3)
        )
        _sts32(bc, t * 4 + offset)
        _sts32(bc + 4, above + prior)
        _sts32(bc + 8, count)
    cute.arch.barrier()


@cute.jit
def _rank_crossing_tile(keys, result, count, take, warp, lane, panels: cutlass.Constexpr):
    """Each of 16 warps ranks two pivots per 32-key register panel."""
    last = count - 1
    others = []
    for p in cutlass.range_constexpr(panels):
        others.append(_lds64(keys + _min32(lane + p * 32, last) * 8))
    pivots = []
    for j in cutlass.range_constexpr(2 * panels):
        pivots.append(_lds64(keys + _min32(warp + j * 16, last) * 8))
    for j in cutlass.range_constexpr(2 * panels):
        ahead = Int32(0)
        for p in cutlass.range_constexpr(panels):
            valid = lane + 32 * p < count
            ahead += _popc(_ballot(Int32(valid & (others[p] > pivots[j]))))
        if (lane == 0) & (warp + j * 16 < count) & (ahead == take - 1):
            _sts64(result, pivots[j])
    cute.arch.barrier()
    return _lds64(result)


@dsl_user_op
def _load_selected_page(table, page, valid, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(table, loc=loc, ip=ip), _iv(page, loc=loc, ip=ip), _iv(valid, loc=loc, ip=ip)],
            "{\n.reg .pred p;\n.reg .b64 a;\nsetp.ne.s32 p, $3, 0;\n"
            "mad.wide.u32 a, $2, 4, $1;\nmov.b32 $0, -1;\n@p ld.global.b32 $0, [a];\n}",
            "=r,l,r,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _gather_failed_quads(
    n_row,
    row,
    fail_mask,
    minimum,
    peers,
    scores_off,
    score_stride,
    keys,
    ctr,
    t,
    lane,
):
    """Read only failed peers. Four coalesced vector planes share one flight."""
    _, floor_word = _split(minimum)
    pending = fail_mask
    while pending != 0:
        source = _low_bit(pending)
        pending = pending & (pending - 1)
        length = _local_count(n_row, source, 16)
        peer_row = (
            _lam.ld_nc_u64(peers + Int64(source) * 8)
            + scores_off
            + Int64(row) * Int64(score_stride) * 4
        )
        n4 = length >> 2
        for base in cutlass.range(0, n4, 4 * 512, unroll=1):
            # A failed reservation is permanent. Only this warp may skip the
            # remaining reads; the CTA still agrees on the full-row fallback.
            observed = Int32(0)
            if lane == 0:
                observed = _atom_shared_add(ctr, Int32(0))
            if _shfl_idx32(observed, Int32(0)) <= 4096:
                lines = []
                for j in cutlass.range_constexpr(4):
                    vec = base + j * 512 + t
                    lines.append(_ldcg_v4_pred(peer_row + Int64(vec) * 16, Int32(vec < n4)))
                for j in cutlass.range_constexpr(4):
                    vec = base + j * 512 + t
                    hi_words = []
                    take_mask = Int32(0)
                    for z in cutlass.range_constexpr(4):
                        # minimum has zero low bits, including for negative scores.
                        hi_word = _score_u_hi(lines[j][z]) ^ Int32(-2147483648)
                        hi_words.append(hi_word)
                        take_mask |= Int32(hi_word >= floor_word) << z
                    if (vec < n4) & (take_mask != 0):
                        at = _atom_shared_add(ctr, _popc(take_mask))
                        tok_base = _token(vec * 4, source, 16)
                        for z in cutlass.range_constexpr(4):
                            slot = at + _popc(take_mask & Int32((1 << z) - 1))
                            if ((take_mask & (1 << z)) != 0) & (slot < 4096):
                                pair = _join((tok_base + z) ^ Int32(-1), hi_words[z])
                                _sts64(keys + slot * 8, pair)
        tail = n4 * 4 + t
        if tail < length:
            tail_key = _mkkey(_ldcg32(peer_row + Int64(tail) * 4), _token(tail, source, 16))
            if tail_key >= minimum:
                tail_slot = _atom_shared_add(ctr, Int32(1))
                if tail_slot < 4096:
                    _sts64(keys + tail_slot * 8, tail_key)


@cute.jit
def _low_band_cut(
    eligible,
    floor_word,
    keys,
    bands,
    counts,
    result,
    hist,
    bc,
    warp,
    lane,
    t,
):
    """Rank the first survivor after dropping eligible-TOPK keys from the low end."""
    # 11 disjoint bands [0,1024), [1024,2048), ..., [2^19,2^20)
    # in unsigned score distance. Each stores up to 64 composite keys and
    # counts *all* members. The reservoir itself remains intact for radix.
    for i in cutlass.range(t, eligible, 512, unroll=1):
        key = _lds64(keys + i * 8)
        _, word = _split(key)
        distance = _sub_u32(word, floor_word)
        if Uint32(distance) < Uint32(1 << 20):
            band = Int32(22) - _clz32(distance | Int32(1023))
            ticket = _atom_shared_add(counts + band * 4, Int32(1))
            if ticket < 64:
                _sts64(bands + (band * 64 + ticket) * 8, key)
    cute.arch.barrier()
    count = Int32(0)
    if lane < 11:
        count = _lds32(counts + lane * 4)
    inclusive = _warp_inclusive_sum(count)
    drop = eligible - TOPK
    hit = _ballot(Int32((inclusive > drop) & (inclusive - count <= drop)))
    threshold = Int64(0)
    ranked = Int32(0)
    if hit != 0:
        band_id = _low_bit(hit)
        size = _shfl_idx32(count, band_id)
        take = _shfl_idx32(inclusive, band_id) - drop
        start = bands + band_id * 512
        if size <= 32:
            threshold = _rank_crossing_tile(start, result, size, take, warp, lane, 1)
            ranked = Int32(1)
        elif size <= 64:
            threshold = _rank_crossing_tile(start, result, size, take, warp, lane, 2)
            ranked = Int32(1)
    if ranked == 0:
        threshold = _select_shared_topk(eligible, keys, hist, bc, warp, lane, t, 512)
    return threshold


@cute.jit
def _scan_bitmap_2k(bits, prefix, wcnt, t, lane, warp):
    """Exclusive popcount scan of 2048 words. Every warp returns the same total."""
    a, b, c, d = _lds_v4(bits + t * 16)
    p1 = _popc(a)
    p2 = p1 + _popc(b)
    p3 = p2 + _popc(c)
    total = p3 + _popc(d)
    inclusive = _warp_inclusive_sum(total)
    if lane == 31:
        _sts32(wcnt + warp * 4, inclusive)
    cute.arch.barrier()
    weight = Int32(0)
    if lane < 16:
        weight = _lds32(wcnt + lane * 4)
    base = _warp_total(weight * Int32(lane < warp)) + inclusive - total
    size = _warp_total(weight)
    _sts_v4(prefix + t * 16, base, base + p1, base + p2, base + p3)
    cute.arch.barrier()
    return size


@cute.jit
def _compressed_order(
    keys,
    win_toks,
    wcnt,
    n_row,
    table_row,
    table_width,
    shift,
    page_mask,
    stride_factor,
    layer_term,
    orow,
    t,
    lane,
    warp,
):
    """Rank 2048 distinct logical tokens in [0,2^21), then remap their slots."""
    # Four disjoint 8 KiB planes reuse the dead reservoir. The first
    # represents 65536 groups; at most TOPK groups can be nonempty.
    groups = keys
    bits = keys + 8192
    prefix = keys + 16384
    slots = keys + 24576
    _sts_v4_zero(groups + t * 16)
    _sts_v4_zero(bits + t * 16)
    toks = _lds_v4(win_toks + t * 16)
    cute.arch.barrier()
    masks = []
    entries = []
    for j in cutlass.range_constexpr(4):
        tok = toks[j]
        valid = (tok >= 0) & (tok < n_row)
        mask = Int32(1) << ((tok >> 5) & 31)
        masks.append(mask)
        if valid:
            _set_winner_bit(groups + (tok >> 10) * 4, mask)
        page = tok >> shift
        entries.append(_load_selected_page(table_row, page, Int32(valid & (page < table_width))))
    cute.arch.barrier()
    _scan_bitmap_2k(groups, prefix, wcnt, t, lane, warp)
    dense = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
    for j in cutlass.range_constexpr(4):
        tok = toks[j]
        dense[j] = Int32(0)
        if (tok >= 0) & (tok < n_row):
            off = (tok >> 10) * 4
            lower = _popc(_lds32(groups + off) & _sub_u32(masks[j], Int32(1)))
            index = _lds32(prefix + off) + lower
            dense[j] = index
            _set_winner_bit(bits + index * 4, Int32(1) << (tok & 31))
    # No reader of group prefixes may overlap the following prefix writes.
    cute.arch.barrier()
    size = _scan_bitmap_2k(bits, prefix, wcnt, t, lane, warp)
    if size == TOPK:
        for j in cutlass.range_constexpr(4):
            tok = toks[j]
            off = dense[j] * 4
            mask = _sub_u32(Int32(1) << (tok & 31), Int32(1))
            pos = _lds32(prefix + off) + _popc(_lds32(bits + off) & mask)
            val = Int32(-1)
            if entries[j] >= 0:
                val = Int32(Int64(entries[j]) * stride_factor + layer_term + Int64(tok & page_mask))
            _sts32(slots + pos * 4, val)
        cute.arch.barrier()
        a, b, c, d = _lds_v4(slots + t * 16)
        _lam.st_v4(orow + Int64(t) * 16, a, b, c, d)
    return Int32(size == TOPK)


class OneShotKeyShardMergeRemapKernel:
    """Single-launch 1-shot MNNVL multicast exchange, exact merge, and KV-pool remap.

    Reuses the exact ``KeyShardPrunedExchange`` workspace (``ws_local``, ``ws_mc``, ``hdr_off``,
    ``cand_off``, ``scores_off``, ``state``) with identical ``state[0]`` slot parity and
    ``0x80000000`` sentinel re-arming.

    When ``world * local_k <= 8192`` (16-warp 512t for ``N <= 4096``, 32-warp 1024t for
    ``N == 8192``):
      - Optional ``pre_pushed=True`` skips pack/gather/send (candidates and headers are pushed
        directly from the local Top-L producer epilogue) and overlaps launch/poll via PDL.
      - Warp-per-rank pipelined poll issues all 16B volatile loads + headers up front, computes
        ``u_min / u_max`` inline, and runs a 1-pass range-adaptive 2048-bin (512t) / 4096-bin
        (1024t) histogram with compact ``<= 256`` tie resolution (plus 2nd adaptive narrowing and
        exact 256-bin byte radix fallback) for 100% FP32 exact Top-2048 selection.
      - Default ``ordered=False`` emits the exact Top-2048 pool rows directly via deterministic
        5-shuffle warp-prefix scatter (zero ``O(2048)`` bitonic sort on the fast path; rare
        ``failing_only`` fallback sorts for cross-rank determinism); ``ordered=True`` runs the
        in-SMEM ``O(2048)`` ascending bitonic sort overlaid on dead ``buf`` SMEM.
    """

    def __init__(
        self,
        world: int,
        local_k: int,
        mcast: bool,
        pre_pushed: bool = False,
        ordered: bool = False,
        stage_winners: bool = False,
        ordered_before: int = 0,
        vote_on_arrival: bool = False,
        rank_tile: bool = False,
    ):
        assert world * local_k >= TOPK, "world * local_k must cover TOPK"
        assert local_k >= 256 and (local_k & (local_k - 1)) == 0
        self.W, self.L, self.mcast = world, local_k, mcast
        self.pre_pushed = bool(pre_pushed)
        self.ordered_before = ordered_before
        self.ordered = bool(ordered)
        self.stage_winners = bool(stage_winners)
        # Both layouts give 16 warps eight keys per thread. TP8 assigns two warps to each rank.
        self.rank_tile = (
            rank_tile
            and stage_winners
            and not ordered
            and (
                (world == 16 and local_k == 256 and pre_pushed)
                or (world == 8 and local_k == 512 and mcast)
            )
        )
        self.vote_on_arrival = vote_on_arrival and pre_pushed and world == 16 and local_k == 256
        layout = oneshot_smem_layout(world, local_k)
        self.threads = layout["threads"]
        self.nw_cta = self.threads // 32
        self.use_reg_keys = layout["use_reg_keys"]
        self.hist_bins = layout["hist_bins"]
        self.hist_replicas = layout["hist_replicas"]
        self.l_shift = local_k.bit_length() - 1
        self.pair_shift = self.l_shift - 1
        self.kpt = (world * local_k) // self.threads
        self.pairs_per_thr = self.kpt // 2
        self.pairs_per_warp = 32 * self.pairs_per_thr
        self.warps_per_rank = max(1, self.nw_cta // world)
        assert not (self.pre_pushed and not self.use_reg_keys), (
            "pre_pushed requires world * local_k <= 8192"
        )
        if self.use_reg_keys:
            assert self.nw_cta % world == 0, "register-resident 1-shot requires nw_cta % world == 0"
        assert self.kpt * self.threads == world * local_k
        buf_i64 = layout["buf_i64"]
        self.buf_bytes = buf_i64 * 8
        # The bitmap occupies the released key scratch. An index-ordered TP16 merge
        # can cover either the exact 1M cache's 160K cutoff or the padded cache's 192K cutoff.
        self.bitmap_words_per_thread = min(
            12 if ordered_before > 163_840 else 10, layout["buf_bytes"] // (512 * 4)
        )

        @cute.struct
        class Smem:
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, buf_i64], 16]
            win_toks: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TOPK], 16]
            hist: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 256], 16]
            hinc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            hb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, world], 16]
            bc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            wmin: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            ctr: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            wcnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]

        self.smem = Smem

    @cute.jit
    def __call__(
        self,
        rows: Int32,
        local_topk: Int64,
        local_scores: Int64,
        local_score_stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        out: Int64,
        out_stride: Int32,
        table_addr: Int64,
        table_stride: Int32,
        table_width: Int32,
        shift: Int32,
        page_mask: Int32,
        stride_factor: Int64,
        layer_term: Int64,
        ws_local: Int64,
        ws_mc: Int64,
        peers: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        scores_off: Int64,
        score_stride: Int32,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        max_spin: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            rows,
            local_topk,
            local_scores,
            local_score_stride,
            kv_lens,
            next_n,
            out,
            out_stride,
            table_addr,
            table_stride,
            table_width,
            shift,
            page_mask,
            stride_factor,
            layer_term,
            ws_local,
            ws_mc,
            peers,
            hdr_off,
            cand_off,
            scores_off,
            score_stride,
            state,
            rows_max,
            rank,
            max_spin,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _select_valid(
        self, n_keys: Int32, keys: Int32, hist2k: Int32, wcnt: Int32, bc: Int32, warp, lane, t
    ):
        """Threshold key of the K largest real keys (excluding ``_ABSENT``) in shared memory.

        Uses 11+11+10 MSB radix passes on the 32-bit score word followed by 11+11+10 tie-break
        passes on the low 32-bit ``~token`` word when needed (used when ``world * local_k > 8192``).
        """
        nthr = self.threads
        remaining = Int32(TOPK)
        pref_hi = Int32(0)
        pref_lo = Int32(0)
        done = Int32(0)
        resolved_hi = Int32(0)
        k = Int64(0)
        lo = Int32(0)
        hi = Int32(0)
        u_hi = Int32(0)
        p0 = Int32(0)
        p1 = Int32(0)
        pl0 = Int32(0)
        pl1 = Int32(0)
        bstar = Int32(0)
        above = Int32(0)
        cnt = Int32(0)

        _sts_v2_zero(hist2k + (t * 2) * 4)
        cute.arch.barrier()

        for i in cutlass.range(t, n_keys, nthr, unroll=1):
            k = _lds64(keys + i * 8)
            if k != Int64(_ABSENT):
                lo, hi = _split(k)
                u_hi = hi ^ Int32(-2147483648)
                _red_shared_add(hist2k + _ushr32(u_hi, Int32(21)) * 4, Int32(1))
        cute.arch.barrier()
        _scan_2048_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
        bstar = _lds32(bc)
        above = _lds32(bc + 4)
        cnt = _lds32(bc + 8)
        remaining = remaining - above
        pref_hi = pref_hi | (bstar << Int32(21))
        if cnt == remaining:
            done = Int32(1)

        if done == 0:
            p0 = _ushr32(pref_hi, Int32(21))
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k != Int64(_ABSENT):
                    lo, hi = _split(k)
                    u_hi = hi ^ Int32(-2147483648)
                    if _ushr32(u_hi, Int32(21)) == p0:
                        _red_shared_add(hist2k + _bfe32(u_hi, Int32(10), Int32(11)) * 4, Int32(1))
            cute.arch.barrier()
            _scan_2048_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            pref_hi = pref_hi | (bstar << Int32(10))
            if cnt == remaining:
                done = Int32(1)

        if done == 0:
            resolved_hi = Int32(1)
            p1 = _ushr32(pref_hi, Int32(10))
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k != Int64(_ABSENT):
                    lo, hi = _split(k)
                    u_hi = hi ^ Int32(-2147483648)
                    if _ushr32(u_hi, Int32(10)) == p1:
                        _red_shared_add(hist2k + (u_hi & Int32(1023)) * 4, Int32(1))
            cute.arch.barrier()
            _scan_1024_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            pref_hi = pref_hi | bstar
            if cnt == remaining:
                done = Int32(1)

        if done == 0:
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k != Int64(_ABSENT):
                    lo, hi = _split(k)
                    if (hi ^ Int32(-2147483648)) == pref_hi:
                        _red_shared_add(hist2k + _ushr32(lo, Int32(21)) * 4, Int32(1))
            cute.arch.barrier()
            _scan_2048_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            pref_lo = pref_lo | (bstar << Int32(21))
            if cnt == remaining:
                done = Int32(1)

        if done == 0:
            pl0 = _ushr32(pref_lo, Int32(21))
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k != Int64(_ABSENT):
                    lo, hi = _split(k)
                    if (hi ^ Int32(-2147483648)) == pref_hi:
                        if _ushr32(lo, Int32(21)) == pl0:
                            _red_shared_add(hist2k + _bfe32(lo, Int32(10), Int32(11)) * 4, Int32(1))
            cute.arch.barrier()
            _scan_2048_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            pref_lo = pref_lo | (bstar << Int32(10))
            if cnt == remaining:
                done = Int32(1)

        if done == 0:
            pl1 = _ushr32(pref_lo, Int32(10))
            for i in cutlass.range(t, n_keys, nthr, unroll=1):
                k = _lds64(keys + i * 8)
                if k != Int64(_ABSENT):
                    lo, hi = _split(k)
                    if (hi ^ Int32(-2147483648)) == pref_hi:
                        if _ushr32(lo, Int32(10)) == pl1:
                            _red_shared_add(hist2k + (lo & Int32(1023)) * 4, Int32(1))
            cute.arch.barrier()
            _scan_1024_1024t_and_clear(hist2k, wcnt, bc, remaining, warp, lane, t)
            bstar = _lds32(bc)
            above = _lds32(bc + 4)
            cnt = _lds32(bc + 8)
            remaining = remaining - above
            pref_lo = pref_lo | bstar

        thr_hi = pref_hi ^ Int32(-2147483648)
        return _join(pref_lo, thr_hi), thr_hi, resolved_hi

    @cute.jit
    def _fallback_smem(
        self,
        n_row,
        r,
        rank,
        fail_mask,
        keys,
        win_toks,
        peers,
        scores_off,
        score_stride,
        hist,
        bc,
        ctr,
        warp,
        lane,
        t,
    ):
        """Exact Top-K of the row into SMEM ``win_toks``: streams local scores only for ranks in
        ``fail_mask`` while reusing received SMEM keys for certified ranks."""
        W, L = self.W, self.L
        l_shift = self.l_shift
        nthr = self.threads
        n_keys = Int32(W * L)
        all_fail = Int32(-1 if W == 32 else (1 << W) - 1)
        remaining = Int32(TOPK)
        prefix = Int64(0)
        done = Int32(0)
        all_equal = Int32(0)
        for ps in cutlass.range_constexpr(8):
            if done == 0:
                sh = 56 - 8 * ps
                if t < 256:
                    _sts32(hist + t * 4, Int32(0))
                if cutlass.const_expr(ps == 0):
                    if t == 0:
                        _sts32(ctr + 4, Int32(-1))  # unsigned min identity (0xFFFFFFFF)
                        _sts32(ctr + 8, Int32(0))  # unsigned max identity (0x00000000)
                cute.arch.barrier()
                t_min_hi = Int32(-1)
                t_max_hi = Int32(0)
                if fail_mask != all_fail:
                    for base in cutlass.range(0, n_keys, nthr, unroll=1):
                        i = base + t
                        bk = Int32(-1)
                        if i < n_keys:
                            src = i >> l_shift
                            if ((fail_mask >> src) & Int32(1)) == 0:
                                k = _lds64(keys + i * 8)
                                if k != Int64(_ABSENT):
                                    if cutlass.const_expr(ps == 0):
                                        _, hi = _split(k)
                                        u_hi = hi ^ Int32(-2147483648)
                                        t_min_hi = _min_u32(t_min_hi, u_hi)
                                        t_max_hi = _max_u32(t_max_hi, u_hi)
                                        bk = _ushr32(u_hi, Int32(24))
                                    else:
                                        u = k ^ Int64(_MIN64)
                                        if _shr64(u, Int32(sh + 8)) == _shr64(
                                            prefix, Int32(sh + 8)
                                        ):
                                            bk = _byte(u, Int32(sh))
                        _hist_add_warp_coalesced(hist, bk)
                # Ring-rotate peer traversal by rank so all W GPUs read disjoint peers (zero incast).
                for step in cutlass.range(0, W, 1, unroll=1):
                    w = (rank + step) & Int32(W - 1)
                    if (_ushr32(fail_mask, w) & Int32(1)) != 0:
                        nw = _local_count(n_row, w, W)
                        srow = (
                            _lam.ld_nc_u64(peers + Int64(w) * 8)
                            + scores_off
                            + Int64(r) * Int64(score_stride) * 4
                        )
                        nw4 = nw >> Int32(2)
                        if cutlass.const_expr(ps == 0):
                            # Unrolled full-tile 16B L1-bypass loads (64 KB/SM in flight) hide MNNVL RTT.
                            u_ps0 = 8 if nthr == 512 else 4
                            step_u = Int32(u_ps0 * nthr)
                            base4 = Int32(0)
                            while base4 + step_u <= nw4:
                                qs = []
                                for q_idx in cutlass.range_constexpr(u_ps0):
                                    vi_q = base4 + Int32(q_idx * nthr) + t
                                    qs.append(_ldcg_v4(srow + Int64(vi_q) * 16))
                                ref_b = Int32(0)
                                thr_same = Int32(1)
                                for q_idx in cutlass.range_constexpr(u_ps0):
                                    x0, x1, x2, x3 = qs[q_idx]
                                    u0 = _score_u_hi(x0)
                                    u1 = _score_u_hi(x1)
                                    u2 = _score_u_hi(x2)
                                    u3 = _score_u_hi(x3)
                                    t_min_hi = _min_u32(
                                        t_min_hi,
                                        _min_u32(_min_u32(u0, u1), _min_u32(u2, u3)),
                                    )
                                    t_max_hi = _max_u32(
                                        t_max_hi,
                                        _max_u32(_max_u32(u0, u1), _max_u32(u2, u3)),
                                    )
                                    b0 = _ushr32(u0, Int32(24))
                                    b1 = _ushr32(u1, Int32(24))
                                    b2 = _ushr32(u2, Int32(24))
                                    b3 = _ushr32(u3, Int32(24))
                                    if cutlass.const_expr(q_idx == 0):
                                        ref_b = b0
                                    thr_same = thr_same & Int32(
                                        ((b0 ^ ref_b) | (b1 ^ ref_b) | (b2 ^ ref_b) | (b3 ^ ref_b))
                                        == 0
                                    )
                                if _hist_try_add_bulk(hist, ref_b, thr_same, 4 * 32 * u_ps0) == 0:
                                    for q_idx in cutlass.range_constexpr(u_ps0):
                                        x0, x1, x2, x3 = qs[q_idx]
                                        b0 = _ushr32(_score_u_hi(x0), Int32(24))
                                        b1 = _ushr32(_score_u_hi(x1), Int32(24))
                                        b2 = _ushr32(_score_u_hi(x2), Int32(24))
                                        b3 = _ushr32(_score_u_hi(x3), Int32(24))
                                        if _hist_try_add128(hist, b0, b1, b2, b3) == 0:
                                            _hist_add_warp_coalesced(hist, b0)
                                            _hist_add_warp_coalesced(hist, b1)
                                            _hist_add_warp_coalesced(hist, b2)
                                            _hist_add_warp_coalesced(hist, b3)
                                base4 = base4 + step_u
                            if base4 < nw4:
                                qs_rem = []
                                for q_idx in cutlass.range_constexpr(u_ps0):
                                    vi_q = base4 + Int32(q_idx * nthr) + t
                                    qs_rem.append(
                                        _ldcg_v4_pred(srow + Int64(vi_q) * 16, Int32(vi_q < nw4))
                                    )
                                for q_idx in cutlass.range_constexpr(u_ps0):
                                    vi_q = base4 + Int32(q_idx * nthr) + t
                                    x0, x1, x2, x3 = qs_rem[q_idx]
                                    b0 = Int32(-1)
                                    b1 = Int32(-1)
                                    b2 = Int32(-1)
                                    b3 = Int32(-1)
                                    if vi_q < nw4:
                                        u0 = _score_u_hi(x0)
                                        u1 = _score_u_hi(x1)
                                        u2 = _score_u_hi(x2)
                                        u3 = _score_u_hi(x3)
                                        t_min_hi = _min_u32(
                                            t_min_hi,
                                            _min_u32(_min_u32(u0, u1), _min_u32(u2, u3)),
                                        )
                                        t_max_hi = _max_u32(
                                            t_max_hi,
                                            _max_u32(_max_u32(u0, u1), _max_u32(u2, u3)),
                                        )
                                        b0 = _ushr32(u0, Int32(24))
                                        b1 = _ushr32(u1, Int32(24))
                                        b2 = _ushr32(u2, Int32(24))
                                        b3 = _ushr32(u3, Int32(24))
                                    if _hist_try_add128(hist, b0, b1, b2, b3) == 0:
                                        _hist_add_warp_coalesced(hist, b0)
                                        _hist_add_warp_coalesced(hist, b1)
                                        _hist_add_warp_coalesced(hist, b2)
                                        _hist_add_warp_coalesced(hist, b3)
                            tail_i = (nw4 << Int32(2)) + t
                            if tail_i < nw:
                                u_hi = _score_u_hi(_ldcg32(srow + Int64(tail_i) * 4))
                                t_min_hi = _min_u32(t_min_hi, u_hi)
                                t_max_hi = _max_u32(t_max_hi, u_hi)
                                _red_shared_add(hist + _ushr32(u_hi, Int32(24)) * 4, Int32(1))
                        else:
                            pref_sh = _shr64(prefix, Int32(sh + 8))
                            for base4 in cutlass.range(0, nw4, nthr, unroll=1):
                                vidx = base4 + t
                                b0 = Int32(-1)
                                b1 = Int32(-1)
                                b2 = Int32(-1)
                                b3 = Int32(-1)
                                if vidx < nw4:
                                    x0, x1, x2, x3 = _ldcg_v4(srow + Int64(vidx) * 16)
                                    tok0 = _token(vidx << Int32(2), w, W)
                                    xs = (x0, x1, x2, x3)
                                    for q in cutlass.range_constexpr(4):
                                        uq_k = _mkkey(xs[q], tok0 + Int32(q)) ^ Int64(_MIN64)
                                        if _shr64(uq_k, Int32(sh + 8)) == pref_sh:
                                            bq = _byte(uq_k, Int32(sh))
                                            if cutlass.const_expr(q == 0):
                                                b0 = bq
                                            elif cutlass.const_expr(q == 1):
                                                b1 = bq
                                            elif cutlass.const_expr(q == 2):
                                                b2 = bq
                                            else:
                                                b3 = bq
                                if _hist_try_add128(hist, b0, b1, b2, b3) == 0:
                                    _hist_add_warp_coalesced(hist, b0)
                                    _hist_add_warp_coalesced(hist, b1)
                                    _hist_add_warp_coalesced(hist, b2)
                                    _hist_add_warp_coalesced(hist, b3)
                            tail_i = (nw4 << Int32(2)) + t
                            if tail_i < nw:
                                uq_k = _mkkey(
                                    _ldcg32(srow + Int64(tail_i) * 4), _token(tail_i, w, W)
                                ) ^ Int64(_MIN64)
                                if _shr64(uq_k, Int32(sh + 8)) == pref_sh:
                                    _red_shared_add(hist + _byte(uq_k, Int32(sh)) * 4, Int32(1))
                if cutlass.const_expr(ps == 0):
                    w_min = _warp_min_u32(t_min_hi)
                    w_max = _warp_max_u32(t_max_hi)
                    if lane == 0:
                        _red_shared_min_u32(ctr + 4, w_min)
                        _red_shared_max_u32(ctr + 8, w_max)
                cute.arch.barrier()
                if cutlass.const_expr(ps == 0):
                    if _lds32(ctr + 4) == _lds32(ctr + 8):
                        all_equal = Int32(1)
                        done = Int32(1)
                if done == 0:
                    if warp == 0:
                        bstar, above, cnt = _scan_bins(hist, lane, remaining)
                        if lane == 0:
                            _sts32(bc, bstar)
                            _sts32(bc + 4, above)
                            _sts32(bc + 8, cnt)
                    cute.arch.barrier()
                    bstar = _lds32(bc)
                    above = _lds32(bc + 4)
                    cnt = _lds32(bc + 8)
                    remaining = remaining - above
                    prefix = prefix | _shl64(Int64(bstar), Int32(sh))
                    if cnt == remaining:
                        done = Int32(1)
        if all_equal != 0:
            # Every score in the row shares the same ordered score key; deterministic GVR tie-break
            # selects the smallest token indices [0, 1, ..., min(TOPK, n_row) - 1].
            n_emit = _min32(n_row, Int32(TOPK))
            for i in cutlass.range(t, n_emit, nthr, unroll=1):
                _sts32(win_toks + i * 4, i)
            if t == 0:
                _sts32(ctr, n_emit)
        else:
            thr = prefix ^ Int64(_MIN64)
            if fail_mask != all_fail:
                for base in cutlass.range(0, n_keys, nthr, unroll=1):
                    i = base + t
                    k = Int64(_ABSENT)
                    if i < n_keys:
                        src = i >> l_shift
                        if ((fail_mask >> src) & Int32(1)) == 0:
                            k = _lds64(keys + i * 8)
                    k_lo, k_hi = _split(k)
                    sel = Int32(k != Int64(_ABSENT)) * Int32(k >= thr)
                    _emit_warp_smem(sel, k_lo ^ Int32(-1), lane, ctr, win_toks)
            for step in cutlass.range(0, W, 1, unroll=1):
                w = (rank + step) & Int32(W - 1)
                if (_ushr32(fail_mask, w) & Int32(1)) != 0:
                    nw = _local_count(n_row, w, W)
                    srow = (
                        _lam.ld_nc_u64(peers + Int64(w) * 8)
                        + scores_off
                        + Int64(r) * Int64(score_stride) * 4
                    )
                    nw4 = nw >> Int32(2)
                    for base4 in cutlass.range(0, nw4, nthr, unroll=1):
                        vidx = base4 + t
                        x0 = Int32(0)
                        x1 = Int32(0)
                        x2 = Int32(0)
                        x3 = Int32(0)
                        tok0 = Int32(0)
                        if vidx < nw4:
                            x0, x1, x2, x3 = _ldcg_v4(srow + Int64(vidx) * 16)
                            tok0 = _token(vidx << Int32(2), w, W)
                        xs = (x0, x1, x2, x3)
                        for q in cutlass.range_constexpr(4):
                            k = Int64(_MIN64)
                            if vidx < nw4:
                                k = _mkkey(xs[q], tok0 + Int32(q))
                            _emit_warp_smem(
                                Int32(vidx < nw4) * Int32(k >= thr),
                                tok0 + Int32(q),
                                lane,
                                ctr,
                                win_toks,
                            )
                    tail_i = (nw4 << Int32(2)) + t
                    k_tl = Int64(_MIN64)
                    tok_tl = Int32(0)
                    if tail_i < nw:
                        tok_tl = _token(tail_i, w, W)
                        k_tl = _mkkey(_ldcg32(srow + Int64(tail_i) * 4), tok_tl)
                    _emit_warp_smem(
                        Int32(tail_i < nw) * Int32(k_tl >= thr), tok_tl, lane, ctr, win_toks
                    )

    @cute.kernel
    def kernel(
        self,
        rows: Int32,
        local_topk: Int64,
        local_scores: Int64,
        local_score_stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        out: Int64,
        out_stride: Int32,
        table_addr: Int64,
        table_stride: Int32,
        table_width: Int32,
        shift: Int32,
        page_mask: Int32,
        stride_factor: Int64,
        layer_term: Int64,
        ws_local: Int64,
        ws_mc: Int64,
        peers: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        scores_off: Int64,
        score_stride: Int32,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        max_spin: Int32,
    ):
        W, L = self.W, self.L
        nthr = self.threads
        nw_cta = self.nw_cta
        warps_per_rank = self.warps_per_rank
        pair_shift = self.pair_shift
        kpt = self.kpt
        pairs_per_thr = self.pairs_per_thr
        pairs_per_warp = self.pairs_per_warp
        is_1024t = self.threads == 1024
        use_reg = self.use_reg_keys

        t, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        st = utils.SmemAllocator().allocate(self.smem)
        keys = st.buf.data_ptr().toint()
        sa = keys
        sb = keys + Int32(TOPK * 4)
        hist_buf = keys
        win_toks = st.win_toks.data_ptr().toint()
        hist256 = st.hist.data_ptr().toint()
        hincs = st.hinc.data_ptr().toint()
        hbs = st.hb.data_ptr().toint()
        bc = st.bc.data_ptr().toint()
        wmin = st.wmin.data_ptr().toint()
        ctr = st.ctr.data_ptr().toint()
        wcnt = st.wcnt.data_ptr().toint()
        if cutlass.const_expr(not self.pre_pushed):
            _lam.griddepcontrol_wait()
        buf = (_ldv32(state) + 1) & 1
        n_row = _row_len(kv_lens, next_n, r)
        want_order = Int32(1 if cutlass.const_expr(self.ordered) else 0)
        if cutlass.const_expr(self.ordered_before > 0 and not self.ordered):
            want_order = Int32(
                n_row + next_n - Int32(1) - (r % next_n) < Int32(self.ordered_before)
            )
        _lam.griddepcontrol_launch_dependents()
        orow = out + Int64(r) * Int64(out_stride) * 4
        req = r // next_n
        if n_row <= TOPK:
            # Short fast-path: direct pool-remapped [0..n_row-1] (-1 padded), zero NVLink traffic.
            if cutlass.const_expr(is_1024t):
                outs2 = []
                for q in cutlass.range_constexpr(2):
                    tok = t * 2 + q
                    o = Int32(-1)
                    if tok < n_row:
                        page = tok >> shift
                        if page < table_width:
                            e = _ldg32(
                                table_addr
                                + (Int64(req) * Int64(table_stride) + Int64(page)) * Int64(4)
                            )
                            if e >= 0:
                                o = Int32(
                                    Int64(e) * stride_factor + layer_term + Int64(tok & page_mask)
                                )
                    outs2.append(o)
                _stg_v2(orow + Int64(t * 2) * Int64(4), outs2[0], outs2[1])
            else:
                outs = []
                for q in cutlass.range_constexpr(4):
                    tok = t * 4 + q
                    o = Int32(-1)
                    if tok < n_row:
                        page = tok >> shift
                        if page < table_width:
                            e = _ldg32(
                                table_addr
                                + (Int64(req) * Int64(table_stride) + Int64(page)) * Int64(4)
                            )
                            if e >= 0:
                                o = Int32(
                                    Int64(e) * stride_factor + layer_term + Int64(tok & page_mask)
                                )
                    outs.append(o)
                _lam.st_v4(orow + Int64(t * 4) * Int64(4), outs[0], outs[1], outs[2], outs[3])
        else:
            rb = Int64(buf) * Int64(rows_max) + Int64(r)
            row_cand = ws_local + cand_off + rb * Int64(W * L) * 8

            if cutlass.const_expr(not self.pre_pushed):
                nl_total = _local_count(n_row, rank, W)
                srow = local_scores + Int64(r) * Int64(local_score_stride) * 4
                trow = local_topk + Int64(r) * Int64(L) * 4
                cand_my_base = cand_off + (rb * W + Int64(rank)) * Int64(L) * 8
                own_base = rank * L
                min_hi = Int32(_INT32_MAX)
                # Pack own L keys (pad invalid with _ABSENT) and issue the 1-shot multicast wave
                # immediately before the boundary_hi barrier.
                for m in cutlass.range(t, L // 2, nthr, unroll=1):
                    i0, i1 = _ldg_v2(trow + Int64(2 * m) * 4)
                    k0 = Int64(_ABSENT)
                    k1 = Int64(_ABSENT)
                    if i0 >= 0:
                        if i0 < nl_total:
                            k0 = _mkkey(_ldg32(srow + Int64(i0) * 4), _token(i0, rank, W))
                    if i1 >= 0:
                        if i1 < nl_total:
                            k1 = _mkkey(_ldg32(srow + Int64(i1) * 4), _token(i1, rank, W))
                    if cutlass.const_expr(not use_reg):
                        _sts64(keys + (own_base + 2 * m) * 8, k0)
                        _sts64(keys + (own_base + 2 * m + 1) * 8, k1)
                    a0, b0 = _split(k0)
                    a1, b1 = _split(k1)
                    if k0 != Int64(_ABSENT):
                        min_hi = _min32(min_hi, b0)
                    if k1 != Int64(_ABSENT):
                        min_hi = _min32(min_hi, b1)
                    _send_v4_sys(
                        self.mcast, W, ws_mc, peers, cand_my_base + Int64(m) * 16, a0, b0, a1, b1
                    )
                min_hi = _warp_min_s32(min_hi)
                if lane == 0:
                    _sts32(wmin + warp * 4, min_hi)
                if t == 0:
                    _sts32(ctr, Int32(0))
                    _sts32(ctr + 4, Int32(-1))
                    _sts32(ctr + 8, Int32(0))
                    _sts32(ctr + 12, Int32(0))
                if cutlass.const_expr(use_reg):
                    # Clear single-copy range-adaptive histogram (8 KiB at 512t, 16 KiB at 1024t).
                    _sts_v4_zero(hist_buf + t * 16)
                cute.arch.barrier()
                if t == 0:
                    b_hi = _lds32(wmin)
                    for w in cutlass.range_constexpr(1, nw_cta):
                        b_hi = _min32(b_hi, _lds32(wmin + w * 4))
                    complete = Int32(2)
                    bound_hi = Int32(1)
                    if nl_total > L:
                        complete = Int32(1)
                        bound_hi = b_hi
                    _sts32(hincs + rank * 4, complete)
                    _sts32(hbs + rank * 4, bound_hi)
                    hoff = hdr_off + (rb * W + Int64(rank)) * 16
                    _send_v4_sys(
                        self.mcast, W, ws_mc, peers, hoff, complete, bound_hi, Int32(1), Int32(1)
                    )

            fail_mask = Int32(0)

            if cutlass.const_expr(use_reg):
                # Warp-per-rank pipelined poll: issue all 16B volatile candidate + header loads up
                # front so NVLink arrivals overlap with SMEM clear and settle.
                srank = warp // Int32(warps_per_rank)
                is_hdr_thr = Int32(lane == 0) * Int32((warp & Int32(warps_per_rank - 1)) == 0)
                p_base = warp * Int32(pairs_per_warp) + lane
                ha = ws_local + hdr_off + (rb * W + Int64(srank)) * 16

                raw = []
                for m in cutlass.range_constexpr(pairs_per_thr):
                    p = p_base + Int32(m * 32)
                    raw.append(_lam.ld_volatile_v4(row_cand + Int64(p) * 16))
                h0 = Int32(0)
                h1 = Int32(0)
                h2 = Int32(0)
                h3 = Int32(0)
                if is_hdr_thr != 0:
                    h0, h1, h2, h3 = _lam.ld_volatile_v4(ha)

                if cutlass.const_expr(self.pre_pushed):
                    if t == 0:
                        _sts32(ctr, Int32(0))
                        _sts32(ctr + 4, Int32(-1))
                        _sts32(ctr + 8, Int32(0))
                        _sts32(ctr + 12, Int32(0))
                    _sts_v4_zero(hist_buf + t * 16)
                    cute.arch.barrier()

                if cutlass.const_expr(self.rank_tile and self.mcast):
                    first, follow_a, follow_b, follow_c = raw[0], raw[1], raw[2], raw[3]
                    if _clean_pair(first[0], first[1], first[2], first[3], Int32(1)) == 0:
                        first = _poll_v4(row_cand + Int64(p_base) * 16, Int32(1), max_spin, state)
                        # Refresh all still-armed lines in flight before settling any of them.
                        follow_a = _lam.ld_volatile_v4(row_cand + Int64(p_base + 32) * 16)
                        follow_b = _lam.ld_volatile_v4(row_cand + Int64(p_base + 64) * 16)
                        follow_c = _lam.ld_volatile_v4(row_cand + Int64(p_base + 96) * 16)
                        if is_hdr_thr != 0:
                            h0, h1, h2, h3 = _lam.ld_volatile_v4(ha)
                    raw = [first, follow_a, follow_b, follow_c]
                lo_regs = []
                hi_regs = []
                t_mn = Int32(-1)
                if cutlass.const_expr(self.rank_tile and self.mcast):
                    bin_ticket = cute.make_rmem_tensor(cute.make_layout((8,)), Int32)
                    for j in cutlass.range_constexpr(8):
                        bin_ticket[j] = Int32(0)
                t_mx = Int32(0)
                for m in cutlass.range_constexpr(pairs_per_thr):
                    p = p_base + Int32(m * 32)
                    addr = row_cand + Int64(p) * 16
                    if cutlass.const_expr(self.rank_tile and self.mcast and m == 0):
                        w0, w1, w2, w3 = raw[0]
                    else:
                        w0, w1, w2, w3 = _settle_v4(
                            addr, raw[m][0], raw[m][1], raw[m][2], raw[m][3], max_spin, state
                        )
                    _lam.st_sentinel_v4(addr)
                    lo_regs.append(w0)
                    hi_regs.append(w1)
                    lo_regs.append(w2)
                    hi_regs.append(w3)
                    if _join(w0, w1) != Int64(_ABSENT):
                        uh = w1 ^ Int32(-2147483648)
                        t_mn = _min_u32(t_mn, uh)
                        t_mx = _max_u32(t_mx, uh)
                        if cutlass.const_expr(self.vote_on_arrival):
                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                bin_ticket[2 * m + 0] = _atom_shared_add(
                                    hist_buf + _score_prefix_bin(uh) * 4, Int32(1)
                                )
                            else:
                                _red_shared_add(hist_buf + _score_prefix_bin(uh) * 4, Int32(1))
                    if _join(w2, w3) != Int64(_ABSENT):
                        uh = w3 ^ Int32(-2147483648)
                        t_mn = _min_u32(t_mn, uh)
                        t_mx = _max_u32(t_mx, uh)
                        if cutlass.const_expr(self.vote_on_arrival):
                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                bin_ticket[2 * m + 1] = _atom_shared_add(
                                    hist_buf + _score_prefix_bin(uh) * 4, Int32(1)
                                )
                            else:
                                _red_shared_add(hist_buf + _score_prefix_bin(uh) * 4, Int32(1))

                if is_hdr_thr != 0:
                    if _clean_pair(h0, h1, h2, h3, Int32(1)) == 0:
                        hv = _poll_v4(ha, Int32(1), max_spin, state)
                        h0, h1 = hv[0], hv[1]
                    if cutlass.const_expr(self.pre_pushed):
                        _sts32(hincs + srank * 4, h0)
                        _sts32(hbs + srank * 4, h1)
                    else:
                        if srank != rank:
                            _sts32(hincs + srank * 4, h0)
                            _sts32(hbs + srank * 4, h1)
                    _lam.st_sentinel_v4(ha)

                wm0 = _warp_min_u32(t_mn)
                wm1 = _warp_max_u32(t_mx)
                if lane == 0:
                    _red_shared_min_u32(ctr + 4, wm0)
                    _red_shared_max_u32(ctr + 8, wm1)
                cute.arch.barrier()

                # Phase 1: 1-pass range-adaptive histogram (2048 bins at 512t / 4096 bins at 1024t)
                # + 2nd adaptive narrowing on wide/skewed bins + compact <=256 tie resolver +
                # exact 256-bin 64-bit byte radix fallback.
                bw_bits = cutlass.const_expr(12 if is_1024t else 11)
                max_bin = cutlass.const_expr((1 << (12 if is_1024t else 11)) - 1)
                u_min = _lds32(ctr + 4)
                u_max = _lds32(ctr + 8)
                p1_all_eq = Int32(0)
                kmin_hi = Int32(_INT32_MAX)
                need_wmin = Int32(1)
                thr = Int64(0)

                if cutlass.const_expr(self.rank_tile and self.mcast):
                    lead_pages = cute.make_rmem_tensor(cute.make_layout((8,)), Int32)
                    for j in cutlass.range_constexpr(8):
                        lead_pages[j] = Int32(-1)
                if u_min == u_max:
                    p1_all_eq = Int32(1)
                    kmin_hi = u_min ^ Int32(-2147483648)
                    need_wmin = Int32(0)
                else:
                    sh_cur = Int32(0)
                    if cutlass.const_expr(not self.vote_on_arrival):
                        diff_u = _sub_u32(u_max, u_min)
                        bw = Int32(32) - _clz32(diff_u | Int32(1))
                        sh_cur = Int32(0)
                        if bw > Int32(bw_bits):
                            sh_cur = bw - Int32(bw_bits)
                        for j in cutlass.range_constexpr(kpt):
                            if _join(lo_regs[j], hi_regs[j]) != Int64(_ABSENT):
                                uh = hi_regs[j] ^ Int32(-2147483648)
                                bn = _sub_ushr_clamp(uh, u_min, sh_cur, Int32(max_bin))
                                if cutlass.const_expr(self.rank_tile and self.mcast):
                                    bin_ticket[j] = _atom_shared_add(hist_buf + bn * 4, Int32(1))
                                else:
                                    _red_shared_add(hist_buf + bn * 4, Int32(1))
                        cute.arch.barrier()
                    if cutlass.const_expr(is_1024t):
                        _scan_4096_1copy_1024t(hist_buf, wcnt, bc, Int32(TOPK), warp, lane, t)
                    else:
                        if cutlass.const_expr(self.rank_tile):
                            _crossing_2048(hist_buf, wcnt, bc, Int32(TOPK), warp, lane, t)
                        else:
                            _scan_2048_1copy_512t(hist_buf, wcnt, bc, Int32(TOPK), warp, lane, t)
                    bstar = _lds32(bc)
                    above = _lds32(bc + 4)
                    cnt_cur = _lds32(bc + 8)
                    rem_cur = Int32(TOPK) - above
                    if cutlass.const_expr(self.vote_on_arrival):
                        u_lo, sh_cur = _score_prefix_range(bstar)
                    else:
                        u_lo = _add_u32(u_min, bstar << sh_cur)

                    if cutlass.const_expr(self.rank_tile and self.mcast):
                        # All winners belong to the crossing bin or a higher bin. The superset
                        # predicate is only for the page read; the exact 64-bit mask gates stores.
                        hint_table_row = table_addr + Int64(req) * Int64(table_stride) * 4
                        hint_floor = u_lo ^ Int32(-2147483648)
                        for j in cutlass.range_constexpr(kpt):
                            hint_tok = lo_regs[j] ^ Int32(-1)
                            hint_page = hint_tok >> shift
                            hint_valid = (want_order == 0) & (hi_regs[j] >= hint_floor)
                            hint_valid = hint_valid & (hint_tok >= 0) & (hint_page < table_width)
                            lead_pages[j] = _load_selected_page(
                                hint_table_row, hint_page, Int32(hint_valid)
                            )
                    if cnt_cur > Int32(256):
                        if cnt_cur != rem_cur:
                            if sh_cur > Int32(0):
                                span1 = (Int32(1) << sh_cur) - Int32(1)
                                sh_ad2 = Int32(0)
                                if sh_cur > Int32(bw_bits):
                                    sh_ad2 = sh_cur - Int32(bw_bits)
                                for j in cutlass.range_constexpr(kpt):
                                    if _join(lo_regs[j], hi_regs[j]) != Int64(_ABSENT):
                                        uh = hi_regs[j] ^ Int32(-2147483648)
                                        if _in_u32_span(uh, u_lo, span1) != 0:
                                            bn2 = _sub_ushr_clamp(uh, u_lo, sh_ad2, Int32(max_bin))
                                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                                bin_ticket[j] = _atom_shared_add(
                                                    hist_buf + bn2 * 4, Int32(1)
                                                )
                                            else:
                                                _red_shared_add(hist_buf + bn2 * 4, Int32(1))
                                cute.arch.barrier()
                                if cutlass.const_expr(is_1024t):
                                    _scan_4096_1copy_1024t(
                                        hist_buf, wcnt, bc, rem_cur, warp, lane, t
                                    )
                                else:
                                    _scan_2048_1copy_512t(
                                        hist_buf, wcnt, bc, rem_cur, warp, lane, t
                                    )
                                bstar2 = _lds32(bc)
                                above2 = _lds32(bc + 4)
                                cnt_cur = _lds32(bc + 8)
                                rem_cur = rem_cur - above2
                                u_lo = _add_u32(u_lo, bstar2 << sh_ad2)
                                sh_cur = sh_ad2

                    if cnt_cur == rem_cur:
                        thr = _join(Int32(0), u_lo ^ Int32(-2147483648))
                        if sh_cur == Int32(0):
                            kmin_hi = u_lo ^ Int32(-2147483648)
                            need_wmin = Int32(0)
                    elif cnt_cur <= Int32(256):
                        span_c = (Int32(1) << sh_cur) - Int32(1)
                        if cutlass.const_expr(self.rank_tile):
                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                # Each atomic histogram vote returned its unique offset within this bin.
                                # If refinement ran, its atomic replaced the first-pass ticket for every
                                # member of the refined range. No order on tickets enters the final scan.
                                for j in cutlass.range_constexpr(kpt):
                                    k_cur = _join(lo_regs[j], hi_regs[j])
                                    uh = hi_regs[j] ^ Int32(-2147483648)
                                    if (k_cur != Int64(_ABSENT)) & (
                                        _in_u32_span(uh, u_lo, span_c) != 0
                                    ):
                                        ticket = bin_ticket[j]
                                        if ticket < 256:
                                            _sts64(keys + ticket * 8, k_cur)
                            else:
                                tie_mask = Int32(0)
                                for j in cutlass.range_constexpr(kpt):
                                    k_cur = _join(lo_regs[j], hi_regs[j])
                                    uh = hi_regs[j] ^ Int32(-2147483648)
                                    member = (k_cur != Int64(_ABSENT)) & (
                                        _in_u32_span(uh, u_lo, span_c) != 0
                                    )
                                    tie_mask = tie_mask | (Int32(member) << j)
                                hits = _popc(tie_mask)
                                inclusive = _warp_inclusive_sum(hits)
                                base = Int32(0)
                                if (lane == 31) & (inclusive != 0):
                                    base = _atom_shared_add(ctr + 12, inclusive)
                                pos = _shfl_idx32(base, Int32(31)) + inclusive - hits
                                for j in cutlass.range_constexpr(kpt):
                                    if (tie_mask & (1 << j)) != 0:
                                        if pos < 256:
                                            _sts64(keys + pos * 8, _join(lo_regs[j], hi_regs[j]))
                                        pos += 1
                            cute.arch.barrier()
                            if cnt_cur <= 32:
                                thr = _rank_crossing_tile(
                                    keys, wmin, cnt_cur, rem_cur, warp, lane, 1
                                )
                            elif cnt_cur <= 64:
                                thr = _rank_crossing_tile(
                                    keys, wmin, cnt_cur, rem_cur, warp, lane, 2
                                )
                            else:
                                thr = _warp_select_tie(keys, wmin, cnt_cur, rem_cur, warp, lane)
                        else:
                            for j in cutlass.range_constexpr(kpt):
                                k_cur = _join(lo_regs[j], hi_regs[j])
                                is_tie = Int32(0)
                                if k_cur != Int64(_ABSENT):
                                    uh = hi_regs[j] ^ Int32(-2147483648)
                                    if _in_u32_span(uh, u_lo, span_c) != 0:
                                        is_tie = Int32(1)
                                bal = _ballot(is_tie)
                                pos0 = Int32(0)
                                if bal != 0:
                                    lead = _low_bit(bal)
                                    if lane == lead:
                                        pos0 = _atom_shared_add(ctr + 12, _popc(bal))
                                    pos0 = _shfl_idx32(pos0, lead)
                                if is_tie != 0:
                                    tp = pos0 + _popc(bal & _lanemask_lt())
                                    if tp < Int32(256):
                                        _sts64(keys + tp * 8, k_cur)
                            cute.arch.barrier()
                            if cutlass.const_expr(self.stage_winners):
                                thr = _warp_select_tie(keys, wmin, cnt_cur, rem_cur, warp, lane)
                            else:
                                thr = _resolve_small_ties_smem(
                                    keys, wmin, cnt_cur, rem_cur, t, warp, lane
                                )
                        _, thr_hi = _split(thr)
                        kmin_hi = thr_hi
                        need_wmin = Int32(0)
                    else:
                        span_c = (Int32(1) << sh_cur) - Int32(1)
                        if t < 256:
                            _sts32(hist256 + t * 4, Int32(0))
                        cute.arch.barrier()
                        rem_r = rem_cur
                        pref64 = Int64(0)
                        done_r = Int32(0)
                        for ps2 in cutlass.range_constexpr(8):
                            if done_r == 0:
                                sh_b = 56 - 8 * ps2
                                for j in cutlass.range_constexpr(kpt):
                                    k_cur = _join(lo_regs[j], hi_regs[j])
                                    if k_cur != Int64(_ABSENT):
                                        uh = hi_regs[j] ^ Int32(-2147483648)
                                        if _in_u32_span(uh, u_lo, span_c) != 0:
                                            uk64 = k_cur ^ Int64(_MIN64)
                                            ok_p = Int32(1)
                                            if cutlass.const_expr(ps2 > 0):
                                                ok_p = Int32(
                                                    _shr64(uk64, Int32(sh_b + 8))
                                                    == _shr64(pref64, Int32(sh_b + 8))
                                                )
                                            if ok_p != 0:
                                                _red_shared_add(
                                                    hist256 + _byte(uk64, Int32(sh_b)) * 4,
                                                    Int32(1),
                                                )
                                cute.arch.barrier()
                                _scan_256_and_clear(hist256, bc, rem_r, warp, lane)
                                bs2 = _lds32(bc)
                                ab2 = _lds32(bc + 4)
                                cn2 = _lds32(bc + 8)
                                rem_r = rem_r - ab2
                                pref64 = pref64 | _shl64(Int64(bs2), Int32(sh_b))
                                if cn2 == rem_r:
                                    done_r = Int32(1)
                        thr = pref64 ^ Int64(_MIN64)
                        need_wmin = Int32(1)

                # Selection mask + fused warp-prefix & kmin_hi reduction in one barrier.
                my_cnt = Int32(0)
                sel_mask = Int32(0)
                kh = Int32(_INT32_MAX)
                if p1_all_eq == 0:
                    for j in cutlass.range_constexpr(kpt):
                        k_cur = _join(lo_regs[j], hi_regs[j])
                        if k_cur != Int64(_ABSENT):
                            if k_cur >= thr:
                                my_cnt = my_cnt + Int32(1)
                                sel_mask = sel_mask | Int32(1 << j)
                                kh = _min32(kh, hi_regs[j])

                if cutlass.const_expr(self.rank_tile):
                    if cutlass.const_expr(self.rank_tile and self.mcast):
                        page_words = lead_pages
                    else:
                        # Only winning lanes issue a page read, before the rank prefix and certificate.
                        hint_table_row = table_addr + Int64(req) * Int64(table_stride) * 4
                        page_words = []
                        for j in cutlass.range_constexpr(kpt):
                            hint_tok = lo_regs[j] ^ Int32(-1)
                            hint_page = hint_tok >> shift
                            hint_valid = (want_order == 0) & ((sel_mask & (1 << j)) != 0)
                            hint_valid = hint_valid & (hint_tok >= 0) & (hint_page < table_width)
                            page_words.append(
                                _load_selected_page(hint_table_row, hint_page, Int32(hint_valid))
                            )
                w_incl = _warp_inclusive_sum(my_cnt)
                if lane == 31:
                    _sts32(wcnt + warp * 4, w_incl)
                if need_wmin != 0:
                    kh = _warp_min_s32(kh)
                    if lane == 0:
                        _sts32(wmin + warp * 4, kh)
                cute.arch.barrier()

                if cutlass.const_expr(self.rank_tile):
                    if need_wmin != 0:
                        source_min = Int32(_INT32_MAX)
                        if lane < nw_cta:
                            source_min = _lds32(wmin + lane * 4)
                        kmin_hi = _warp_min_u32(source_min ^ Int32(-2147483648)) ^ Int32(
                            -2147483648
                        )
                    failed = Int32(0)
                    if lane < W:
                        incomplete = _lds32(hincs + lane * 4)
                        bound = _lds32(hbs + lane * 4)
                        failed = Int32((incomplete == 1) & (bound >= kmin_hi))
                    fail_mask = _ballot(failed)
                else:
                    if need_wmin != 0:
                        kmin_hi = _lds32(wmin)
                        for w in cutlass.range_constexpr(1, nw_cta):
                            kmin_hi = _min32(kmin_hi, _lds32(wmin + w * 4))

                    for w in cutlass.range_constexpr(W):
                        if _lds32(hincs + w * 4) == 1:
                            if _lds32(hbs + w * 4) >= kmin_hi:
                                fail_mask = fail_mask | Int32(_bit32(w))

                if fail_mask == 0:
                    if p1_all_eq != 0:
                        if want_order != 0:
                            for i_eq in cutlass.range(t, TOPK, nthr, unroll=1):
                                _sts32(win_toks + i_eq * 4, i_eq)
                            if t == 0:
                                _sts32(ctr, Int32(TOPK))
                            cute.arch.barrier()
                        else:
                            if cutlass.const_expr(is_1024t):
                                outs2 = []
                                for q in cutlass.range_constexpr(2):
                                    tok = t * 2 + q
                                    o = Int32(-1)
                                    page = tok >> shift
                                    if page < table_width:
                                        e = _ldg32(
                                            table_addr
                                            + (Int64(req) * Int64(table_stride) + Int64(page))
                                            * Int64(4)
                                        )
                                        if e >= 0:
                                            o = Int32(
                                                Int64(e) * stride_factor
                                                + layer_term
                                                + Int64(tok & page_mask)
                                            )
                                    outs2.append(o)
                                _stg_v2(orow + Int64(t * 2) * Int64(4), outs2[0], outs2[1])
                            else:
                                outs = []
                                for q in cutlass.range_constexpr(4):
                                    tok = t * 4 + q
                                    o = Int32(-1)
                                    page = tok >> shift
                                    if page < table_width:
                                        e = _ldg32(
                                            table_addr
                                            + (Int64(req) * Int64(table_stride) + Int64(page))
                                            * Int64(4)
                                        )
                                        if e >= 0:
                                            o = Int32(
                                                Int64(e) * stride_factor
                                                + layer_term
                                                + Int64(tok & page_mask)
                                            )
                                    outs.append(o)
                                _lam.st_v4(
                                    orow + Int64(t * 4) * Int64(4),
                                    outs[0],
                                    outs[1],
                                    outs[2],
                                    outs[3],
                                )
                    else:
                        # The exclusive warp prefix preserves the rank, lane and register order.
                        wv = Int32(0)
                        if lane < Int32(nw_cta):
                            wv = _lds32(wcnt + lane * 4)
                        if cutlass.const_expr(self.rank_tile):
                            w_base = _warp_total(wv * Int32(lane < warp))
                        else:
                            wincl_b = _warp_inclusive_sum(wv)
                            w_base = _shfl_idx32(wincl_b - wv, warp)
                        pos = w_base + w_incl - my_cnt
                        if cutlass.const_expr(
                            self.ordered or self.stage_winners or self.ordered_before > 0
                        ):
                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                for j in cutlass.range_constexpr(kpt):
                                    offset = pos + _popc(sel_mask & Int32((1 << j) - 1))
                                    if (sel_mask & Int32(1 << j)) != 0:
                                        if offset < TOPK:
                                            tok = lo_regs[j] ^ Int32(-1)
                                            if cutlass.const_expr(self.rank_tile):
                                                if want_order == 0:
                                                    entry = page_words[j]
                                                    slot = Int32(-1)
                                                    if entry >= 0:
                                                        slot = Int32(
                                                            Int64(entry) * stride_factor
                                                            + layer_term
                                                            + Int64(tok & page_mask)
                                                        )
                                                    tok = slot
                                            _sts32(win_toks + offset * 4, tok)
                            else:
                                for j in cutlass.range_constexpr(kpt):
                                    if (sel_mask & Int32(1 << j)) != 0:
                                        if pos < TOPK:
                                            tok = lo_regs[j] ^ Int32(-1)
                                            if cutlass.const_expr(self.rank_tile):
                                                if want_order == 0:
                                                    entry = page_words[j]
                                                    slot = Int32(-1)
                                                    if entry >= 0:
                                                        slot = Int32(
                                                            Int64(entry) * stride_factor
                                                            + layer_term
                                                            + Int64(tok & page_mask)
                                                        )
                                                    tok = slot
                                            _sts32(win_toks + pos * 4, tok)
                                            pos = pos + Int32(1)
                            if want_order != 0:
                                if t == 0:
                                    _sts32(ctr, Int32(TOPK))
                            cute.arch.barrier()
                            if (
                                cutlass.const_expr(self.stage_winners or self.ordered_before > 0)
                                and want_order == 0
                            ):
                                if cutlass.const_expr(self.rank_tile):
                                    a, b, c, d = _lds_v4(win_toks + t * 16)
                                    _lam.st_v4(orow + Int64(t) * 16, a, b, c, d)
                                else:
                                    # The prefix scan fixes the order. Consecutive lanes now map and store
                                    # consecutive winners regardless of which lanes selected them.
                                    table_row = table_addr + Int64(req) * Int64(table_stride) * 4
                                    for j in cutlass.range_constexpr(TOPK // nthr):
                                        idx = j * nthr + t
                                        tok = _lds32(win_toks + idx * 4)
                                        o = _winner_pool_row(
                                            tok,
                                            table_row,
                                            table_width,
                                            shift,
                                            page_mask,
                                            stride_factor,
                                            layer_term,
                                        )
                                        _stg32(orow + Int64(idx) * 4, o)
                        else:
                            for j in cutlass.range_constexpr(kpt):
                                if (sel_mask & Int32(1 << j)) != 0:
                                    tok = lo_regs[j] ^ Int32(-1)
                                    o = Int32(-1)
                                    page = tok >> shift
                                    if page < table_width:
                                        e = _ldg32(
                                            table_addr
                                            + (Int64(req) * Int64(table_stride) + Int64(page))
                                            * Int64(4)
                                        )
                                        if e >= 0:
                                            o = Int32(
                                                Int64(e) * stride_factor
                                                + layer_term
                                                + Int64(tok & page_mask)
                                            )
                                    if pos < TOPK:
                                        _stg32(orow + Int64(pos) * Int64(4), o)
                                        pos = pos + Int32(1)
                else:
                    if cutlass.const_expr(self.pre_pushed):
                        _lam.griddepcontrol_wait()
                    if t == 0:
                        _sts32(ctr, Int32(0))
                        _lam.atom_add_relaxed_u32(state + Int64(8), Int32(1))
                    if cutlass.const_expr(self.rank_tile and self.mcast and W == 16):
                        if t < 11:
                            _sts32(wcnt + t * 4, Int32(0))
                    cute.arch.barrier()
                    rescued = Int32(0)
                    if cutlass.const_expr(W == 16 and L == 256 and self.pre_pushed):
                        if p1_all_eq == 0:
                            minimum = _join(Int32(0), kmin_hi)
                            # The complete local score rows replace the truncated packets of failing ranks.
                            for idx in cutlass.range_constexpr(kpt):
                                k = _join(lo_regs[idx], hi_regs[idx])
                                keep = Int32(
                                    ((_ushr32(fail_mask, srank) & 1) == 0)
                                    & (k != Int64(_ABSENT))
                                    & (k >= minimum)
                                )
                                _append_bounded_rescue_key(k, keep, lane, ctr, keys, W * L)
                            if cutlass.const_expr(self.rank_tile and self.mcast):
                                _gather_failed_quads(
                                    n_row,
                                    r,
                                    fail_mask,
                                    minimum,
                                    peers,
                                    scores_off,
                                    score_stride,
                                    keys,
                                    ctr,
                                    t,
                                    lane,
                                )
                            else:
                                _gather_missing_shard_scores(
                                    n_row,
                                    r,
                                    fail_mask,
                                    minimum,
                                    peers,
                                    scores_off,
                                    score_stride,
                                    keys,
                                    ctr,
                                    t,
                                    lane,
                                    W,
                                    nthr,
                                    W * L,
                                    self.vote_on_arrival,
                                )
                            cute.arch.barrier()
                            eligible = _lds32(ctr)
                            cute.arch.barrier()
                            if TOPK <= eligible and eligible <= W * L:
                                cutoff = minimum
                                if eligible > TOPK:
                                    if cutlass.const_expr(self.rank_tile and self.mcast):
                                        cutoff = _low_band_cut(
                                            eligible,
                                            kmin_hi,
                                            keys,
                                            win_toks,
                                            wcnt,
                                            wmin,
                                            hist256,
                                            bc,
                                            warp,
                                            lane,
                                            t,
                                        )
                                    else:
                                        cutoff = _select_shared_topk(
                                            eligible, keys, hist256, bc, warp, lane, t, nthr
                                        )
                                if t == 0:
                                    _sts32(ctr, Int32(0))
                                cute.arch.barrier()
                                for base in cutlass.range(0, eligible, nthr, unroll=1):
                                    i = base + t
                                    k = Int64(_MIN64)
                                    if i < eligible:
                                        k = _lds64(keys + i * 8)
                                    token_bits, _ = _split(k)
                                    _emit_warp_smem(
                                        Int32((i < eligible) & (k >= cutoff)),
                                        token_bits ^ Int32(-1),
                                        lane,
                                        ctr,
                                        win_toks,
                                    )
                                cute.arch.barrier()
                                rescued = Int32(1)
                    if rescued == 0:
                        # Materialize register keys in canonical rank-major order for _fallback_smem.
                        for m in cutlass.range_constexpr(pairs_per_thr):
                            p = p_base + Int32(m * 32)
                            _sts64(keys + (2 * p) * 8, _join(lo_regs[2 * m], hi_regs[2 * m]))
                            _sts64(
                                keys + (2 * p + 1) * 8,
                                _join(lo_regs[2 * m + 1], hi_regs[2 * m + 1]),
                            )
                        if t == 0:
                            _sts32(ctr, Int32(0))
                        cute.arch.barrier()
                        self._fallback_smem(
                            n_row,
                            r,
                            rank,
                            fail_mask,
                            keys,
                            win_toks,
                            peers,
                            scores_off,
                            score_stride,
                            hist256,
                            bc,
                            ctr,
                            warp,
                            lane,
                            t,
                        )
                        cute.arch.barrier()
            else:
                # SMEM-backed candidate key path for world * local_k > 8192 (e.g. 16384 keys).
                for p in cutlass.range(t, W * L // 2, nthr, unroll=1):
                    a = row_cand + Int64(p) * 16
                    v4 = _poll_v4(a, Int32(1), max_spin, state)
                    if (p >> pair_shift) != rank:
                        _sts64(keys + (2 * p) * 8, _join(v4[0], v4[1]))
                        _sts64(keys + (2 * p + 1) * 8, _join(v4[2], v4[3]))
                    _lam.st_sentinel_v4(a)
                if t < W:
                    ha = ws_local + hdr_off + (rb * W + Int64(t)) * 16
                    h = _poll_v4(ha, Int32(1), max_spin, state)
                    if t != rank:
                        _sts32(hincs + t * 4, h[0])
                        _sts32(hbs + t * 4, h[1])
                    _lam.st_sentinel_v4(ha)
                cute.arch.barrier()

                n_keys = Int32(W * L)
                thr, thr_hi, resolved_hi = self._select_valid(
                    n_keys, keys, win_toks, wcnt, bc, warp, lane, t
                )
                kmin_hi = thr_hi
                if resolved_hi == 0:
                    kh = Int32(_INT32_MAX)
                    for i in cutlass.range(t, n_keys, nthr, unroll=1):
                        k = _lds64(keys + i * 8)
                        if k != Int64(_ABSENT):
                            if k >= thr:
                                _, hi = _split(k)
                                kh = _min32(kh, hi)
                    kh = _warp_min_s32(kh)
                    if lane == 0:
                        _sts32(wmin + warp * 4, kh)
                    cute.arch.barrier()
                    kmin_hi = _lds32(wmin)
                    for w in cutlass.range_constexpr(1, nw_cta):
                        kmin_hi = _min32(kmin_hi, _lds32(wmin + w * 4))

                for w in cutlass.range_constexpr(W):
                    if _lds32(hincs + w * 4) == 1:
                        if _lds32(hbs + w * 4) >= kmin_hi:
                            fail_mask = fail_mask | Int32(_bit32(w))

                if fail_mask == 0:
                    for base in cutlass.range(0, n_keys, nthr, unroll=1):
                        i = base + t
                        k = Int64(_ABSENT)
                        if i < n_keys:
                            k = _lds64(keys + i * 8)
                        lo, hi = _split(k)
                        sel = Int32(k != Int64(_ABSENT)) * Int32(k >= thr)
                        _emit_warp_smem(sel, lo ^ Int32(-1), lane, ctr, win_toks)
                else:
                    if t == 0:
                        _lam.atom_add_relaxed_u32(state + Int64(8), Int32(1))
                    self._fallback_smem(
                        n_row,
                        r,
                        rank,
                        fail_mask,
                        keys,
                        win_toks,
                        peers,
                        scores_off,
                        score_stride,
                        hist256,
                        bc,
                        ctr,
                        warp,
                        lane,
                        t,
                    )
                cute.arch.barrier()

            # Phase 2: O(2048) KV-independent ascending bitonic sort overlaid on dead buf SMEM,
            # run when ordered=True, when use_reg=False, or on rare fail_mask != 0 fallback.
            run_phase2 = (
                Int32(1)
                if cutlass.const_expr(self.ordered or not use_reg)
                else Int32((fail_mask != 0) | (want_order != 0))
            )
            use_bitmap = Int32(0)
            if cutlass.const_expr(
                self.ordered_before > 0 and nthr == 512 and self.buf_bytes >= 5120 * 4
            ):
                use_bitmap = Int32(
                    (want_order != 0)
                    & (fail_mask == 0)
                    & (n_row <= 512 * 32 * self.bitmap_words_per_thread)
                    & (_lds32(ctr) == TOPK)
                )
            emitted_bitmap = Int32(0)
            if use_bitmap != 0:
                emitted_bitmap = _prefix_bitmap_emit(
                    keys,
                    win_toks,
                    wcnt,
                    table_addr + Int64(req) * Int64(table_stride) * 4,
                    table_width,
                    shift,
                    page_mask,
                    stride_factor,
                    layer_term,
                    orow,
                    t,
                    lane,
                    warp,
                    self.bitmap_words_per_thread,
                )
            if cutlass.const_expr(self.rank_tile and self.mcast and W == 16):
                if (fail_mask != 0) & (n_row <= (1 << 21)) & (_lds32(ctr) == TOPK):
                    emitted_bitmap = _compressed_order(
                        keys,
                        win_toks,
                        wcnt,
                        n_row,
                        table_addr + Int64(req) * Int64(table_stride) * 4,
                        table_width,
                        shift,
                        page_mask,
                        stride_factor,
                        layer_term,
                        orow,
                        t,
                        lane,
                        warp,
                    )
            if (run_phase2 != 0) & (emitted_bitmap == 0):
                n_out = _lds32(ctr)
                if cutlass.const_expr(is_1024t):
                    v0, v1 = _lds_v2(win_toks + t * 8)
                    if t * 2 + 0 >= n_out:
                        v0 = Int32(_INT32_MAX)
                    if t * 2 + 1 >= n_out:
                        v1 = Int32(_INT32_MAX)
                    v0, v1 = _bitonic_sort_2048_1024t(v0, v1, sa, sb, t)
                    vs2 = (v0, v1)
                    outs2 = []
                    for q in cutlass.range_constexpr(2):
                        tok = vs2[q]
                        o = Int32(-1)
                        if tok < Int32(_INT32_MAX):
                            page = tok >> shift
                            if page < table_width:
                                e = _ldg32(
                                    table_addr
                                    + (Int64(req) * Int64(table_stride) + Int64(page)) * Int64(4)
                                )
                                if e >= 0:
                                    o = Int32(
                                        Int64(e) * stride_factor
                                        + layer_term
                                        + Int64(tok & page_mask)
                                    )
                        outs2.append(o)
                    _stg_v2(orow + Int64(t * 2) * Int64(4), outs2[0], outs2[1])
                else:
                    v0, v1, v2, v3 = _lds_v4(win_toks + t * 16)
                    if t * 4 + 0 >= n_out:
                        v0 = Int32(_INT32_MAX)
                    if t * 4 + 1 >= n_out:
                        v1 = Int32(_INT32_MAX)
                    if t * 4 + 2 >= n_out:
                        v2 = Int32(_INT32_MAX)
                    if t * 4 + 3 >= n_out:
                        v3 = Int32(_INT32_MAX)
                    v0, v1, v2, v3 = _bitonic_sort_2048_512t(v0, v1, v2, v3, sa, sb, t)
                    vs = (v0, v1, v2, v3)
                    outs = []
                    for q in cutlass.range_constexpr(4):
                        tok = vs[q]
                        o = Int32(-1)
                        if tok < Int32(_INT32_MAX):
                            page = tok >> shift
                            if page < table_width:
                                e = _ldg32(
                                    table_addr
                                    + (Int64(req) * Int64(table_stride) + Int64(page)) * Int64(4)
                                )
                                if e >= 0:
                                    o = Int32(
                                        Int64(e) * stride_factor
                                        + layer_term
                                        + Int64(tok & page_mask)
                                    )
                        outs.append(o)
                    _lam.st_v4(orow + Int64(t * 4) * Int64(4), outs[0], outs[1], outs[2], outs[3])
        # Wait for the pre-pushed producer grid to complete before advancing the slot parity counter.
        if cutlass.const_expr(self.pre_pushed):
            _lam.griddepcontrol_wait()
        # The last CTA advances the call counter (every thread of every CTA has read it and
        # completed its sentinel re-arms).
        cute.arch.barrier()
        if t == 0:
            old = _lam.atom_add_acq_rel_u32(state + Int64(4), Int32(1))
            if old == rows - 1:
                _lam.st_u32(state + Int64(4), Int32(0))
                _lam.red_release_add(state, Int32(1))


OneShotKeyShardMergeRemapKernel.kernel.set_name_prefix(
    OneShotKeyShardMergeRemapKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _ladder_step(world: int) -> int:
    """Ladder rank step K / (4 W)."""
    return TOPK // (4 * world)


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


def _stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


@functools.cache
def _ladder_launch(world: int, local_k: int, mcast: bool):
    a = Int64(1 << 20)
    return cute.compile(
        KeyShardLadderKernel(world, local_k, mcast),
        Int32(1),
        a,
        a,
        Int32(256),
        a,
        a,
        Int32(5),
        a,
        a,
        Int64(0),
        a,
        Int32(1),
        Int32(0),
        _stream(),
    )


@functools.cache
def _push_launch(world: int, local_k: int, mcast: bool):
    a = Int64(1 << 20)
    return cute.compile(
        KeyShardPushKernel(world, local_k, mcast),
        Int32(1),
        a,
        a,
        Int32(5),
        a,
        a,
        a,
        Int64(0),
        Int64(0),
        Int64(0),
        a,
        Int32(1),
        Int32(0),
        Int32(1),
        _stream(),
    )


@functools.cache
def _merge_launch(world: int, local_k: int):
    a = Int64(1 << 20)
    return cute.compile(
        KeyShardMergeKernel(world, local_k),
        Int32(1),
        a,
        Int32(TOPK),
        a,
        Int32(5),
        a,
        a,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(256),
        a,
        Int32(1),
        Int32(1),
        _stream(),
    )


@functools.cache
def _oneshot_remap_launch(
    world: int,
    local_k: int,
    mcast: bool,
    pre_pushed: bool = False,
    ordered: bool = False,
    stage_winners: bool = False,
    ordered_before: int = 0,
    vote_on_arrival: bool = False,
    rank_tile: bool = False,
):
    a = Int64(1 << 20)
    return cute.compile(
        OneShotKeyShardMergeRemapKernel(
            world,
            local_k,
            mcast,
            pre_pushed=pre_pushed,
            ordered=ordered,
            stage_winners=stage_winners,
            ordered_before=ordered_before,
            vote_on_arrival=vote_on_arrival,
            rank_tile=rank_tile,
        ),
        Int32(1),
        a,
        a,
        Int32(256),
        a,
        Int32(5),
        a,
        Int32(TOPK),
        a,
        Int32(1),
        Int32(1),
        Int32(6),
        Int32(63),
        Int64(1),
        Int64(0),
        a,
        a,
        a,
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(256),
        a,
        Int32(1),
        Int32(0),
        Int32(1),
        _stream(),
    )


class KeyShardPublishKernel:
    """Publish each row's complete local Top-L and its lowest score to every receiver."""

    def __init__(self, world: int, local_k: int, mcast: bool):
        self.world = world
        self.local_k = local_k
        self.mcast = mcast
        self.threads = min(256, local_k // 2)
        warps = self.threads // 32

        @cute.struct
        class Smem:
            minima: cute.struct.MemRange[cutlass.Int32, warps]

        self.smem = Smem

    @cute.jit
    def __call__(
        self,
        rows: Int32,
        local_topk: Int64,
        scores: Int64,
        stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        mc: Int64,
        peers: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        # Publishing finishes on this peer before any of its receive CTAs can poll.
        self.kernel(
            local_topk,
            scores,
            stride,
            kv_lens,
            next_n,
            mc,
            peers,
            hdr_off,
            cand_off,
            state,
            rows_max,
            rank,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_topk: Int64,
        scores: Int64,
        stride: Int32,
        kv_lens: Int64,
        next_n: Int32,
        mc: Int64,
        peers: Int64,
        hdr_off: Int64,
        cand_off: Int64,
        state: Int64,
        rows_max: Int32,
        rank: Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        minima = utils.SmemAllocator().allocate(self.smem).minima.data_ptr().toint()
        n_row = _row_len(kv_lens, next_n, row)
        if n_row > TOPK:
            slot = (_ldv32(state) + 1) & 1
            sender = (Int64(slot) * Int64(rows_max) + Int64(row)) * self.world + Int64(rank)
            n_local = _local_count(n_row, rank, self.world)
            lowest = Int32(_INT32_MAX)
            score_row = scores + Int64(row) * Int64(stride) * 4
            indices = local_topk + Int64(row) * self.local_k * 4
            for part in cutlass.range_constexpr(self.local_k // (2 * self.threads)):
                pair = part * self.threads + t
                i0, i1 = _ldg_v2(indices + Int64(pair) * 8)
                words = []
                for col in (i0, i1):
                    key = Int64(_ABSENT)
                    if col >= 0 and col < n_local:
                        key = _mkkey(
                            _ldg32(score_row + Int64(col) * 4), _token(col, rank, self.world)
                        )
                        _, hi = _split(key)
                        lowest = _min32(lowest, hi)
                    lo, hi = _split(key)
                    words.extend((lo, hi))
                _send_v4_sys(
                    self.mcast,
                    self.world,
                    mc,
                    peers,
                    cand_off + sender * self.local_k * 8 + Int64(pair) * 16,
                    *words,
                )
            lowest = _warp_min_s32(lowest)
            if lane == 0:
                _sts32(minima + warp * 4, lowest)
            cute.arch.barrier()
            if t == 0:
                lowest = _lds32(minima)
                for w in cutlass.range_constexpr(1, self.threads // 32):
                    lowest = _min32(lowest, _lds32(minima + w * 4))
                complete = Int32(2)
                boundary = Int32(1)
                if n_local > self.local_k:
                    complete = Int32(1)
                    boundary = lowest
                _send_v4_sys(
                    self.mcast,
                    self.world,
                    mc,
                    peers,
                    hdr_off + sender * 16,
                    complete,
                    boundary,
                    Int32(1),
                    Int32(1),
                )


KeyShardPublishKernel.kernel.set_name_prefix(
    KeyShardPublishKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _publish_launch(world: int, local_k: int, mcast: bool):
    ptr = Int64(1 << 20)
    size = Int32(1)
    return cute.compile(
        KeyShardPublishKernel(world, local_k, mcast),
        size,
        ptr,
        ptr,
        size,
        ptr,
        size,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        size,
        size,
        _stream(),
    )


class KeyShardPrunedExchange:
    """Workspace and launches of the pruned exchange + merge (``K = 2048``).

    ``buffers`` are this rank's views of every rank's symmetric buffer (rank order); ``mc`` the multicast address of
    the same allocation, or 0 to store to every peer mapping instead (also how plain local tensors emulate ``world``
    ranks on one GPU in tests). Every rank's buffer has the same layout:

      int64 ladder[2][rows][W][P]          int32 x4 header[2][rows][W]       int64 keys[2][rows][W][L]
      fp32  scores[rows][width]            this rank's local logits (``local_logits``; peers read them on fallback)

    The ladder, header and key regions must be all ``0x80000000`` words before the first call (``rearm``).
    """

    def __init__(
        self,
        buffers: List[torch.Tensor],
        rank: int,
        rows_max: int,
        top_k: int,
        local_width: int,
        local_k: int,
        mc: int = 0,
        max_spin: int = 1 << 26,
    ):
        self.world = len(buffers)
        W = self.world
        assert W & (W - 1) == 0 and 4 <= W <= 32, "a power-of-two group of 4 to 32 ranks"
        assert top_k == TOPK, f"the exchange serves Top-{TOPK}"
        assert local_k in (256, 512, 1024) and local_k * 2 >= TOPK // W and local_k <= top_k
        assert W * local_k * 8 <= 128 * 1024, "the merge keeps every received key in shared memory"
        self.rank = rank
        self.rows_max = rows_max
        self.top_k = top_k
        self.local_k = local_k
        self.local_width = -(-local_width // 256) * 256
        self.mc = int(mc)
        self.max_spin = max_spin
        self.lad_off = 0
        self.hdr_off = NUM_SLOTS * rows_max * W * P * 8
        self.cand_off = self.hdr_off + NUM_SLOTS * rows_max * W * 16
        self.scores_off = self.cand_off + NUM_SLOTS * rows_max * W * local_k * 8
        need = self.bytes_needed(rows_max, W, local_k, self.local_width)
        mine = buffers[rank]
        assert mine.numel() * mine.element_size() >= need and mine.data_ptr() % 16 == 0
        # The kernels address the peers' buffers through their base addresses: keep them alive.
        self.buffers = list(buffers)
        dev = mine.device
        self.base = mine.data_ptr()
        self.peers = torch.tensor([b.data_ptr() for b in buffers], dtype=torch.int64, device=dev)
        raw = mine.view(torch.uint8)
        self.lamport = raw[: self.scores_off].view(torch.int32)
        self.local_logits = (
            raw[self.scores_off : self.scores_off + rows_max * self.local_width * 4]
            .view(torch.float32)
            .view(rows_max, self.local_width)
        )
        self.sorted = torch.empty(rows_max, local_k, dtype=torch.int64, device=dev)
        # [call counter, CTA ticket, fallback rows, poll timeouts]
        self.state = torch.zeros(4, dtype=torch.int32, device=dev)

    @staticmethod
    def bytes_needed(rows_max: int, world: int, local_k: int, local_width: int) -> int:
        local_width = -(-local_width // 256) * 256
        return (
            NUM_SLOTS * rows_max * world * (P * 8 + 16 + local_k * 8) + rows_max * local_width * 4
        )

    def rearm(self) -> None:
        """Every exchanged word of this rank's buffer empty (before the group's first call)."""
        self.lamport.fill_(SENTINEL)

    def ladder(self, local_topk: torch.Tensor, kv_lens: torch.Tensor, next_n: int) -> None:
        """Launch 1: sort the rows' local Top-``local_k`` (local column indices of ``local_logits``, -1 padded) and send
        the ladders. ``kv_lens`` [rows / next_n] int32: each sequence's key count (row ``r`` sees ``kv_lens[r //
        next_n] - next_n + 1 + r % next_n`` keys)."""
        rows = local_topk.shape[0]
        assert (
            rows <= self.rows_max
            and local_topk.shape[1] == self.local_k
            and local_topk.is_contiguous()
            and local_topk.dtype == torch.int32
            and kv_lens.dtype == torch.int32
        )
        _ladder_launch(self.world, self.local_k, self.mc != 0)(
            Int32(rows),
            Int64(local_topk.data_ptr()),
            Int64(self.base + self.scores_off),
            Int32(self.local_width),
            Int64(self.sorted.data_ptr()),
            Int64(kv_lens.data_ptr()),
            Int32(next_n),
            Int64(self.mc),
            Int64(self.peers.data_ptr()),
            Int64(self.lad_off),
            Int64(self.state.data_ptr()),
            Int32(self.rows_max),
            Int32(self.rank),
            _stream(),
        )

    def push(self, rows: int, kv_lens: torch.Tensor, next_n: int) -> None:
        """Launch 2: the bound from every rank's ladder; send this rank's keys >= it and the header."""
        _push_launch(self.world, self.local_k, self.mc != 0)(
            Int32(rows),
            Int64(self.sorted.data_ptr()),
            Int64(kv_lens.data_ptr()),
            Int32(next_n),
            Int64(self.base),
            Int64(self.mc),
            Int64(self.peers.data_ptr()),
            Int64(self.lad_off),
            Int64(self.hdr_off),
            Int64(self.cand_off),
            Int64(self.state.data_ptr()),
            Int32(self.rows_max),
            Int32(self.rank),
            Int32(self.max_spin),
            _stream(),
        )

    def merge(self, out: torch.Tensor, kv_lens: torch.Tensor, next_n: int) -> None:
        """Launch 3: every row's global Top-K token indices (any order, -1 padded) into ``out`` [rows, top_k]."""
        rows = out.shape[0]
        assert out.stride(1) == 1 and out.shape[1] == self.top_k and out.dtype == torch.int32
        _merge_launch(self.world, self.local_k)(
            Int32(rows),
            Int64(out.data_ptr()),
            Int32(out.stride(0) if rows > 1 else self.top_k),
            Int64(kv_lens.data_ptr()),
            Int32(next_n),
            Int64(self.base),
            Int64(self.peers.data_ptr()),
            Int64(self.lad_off),
            Int64(self.hdr_off),
            Int64(self.cand_off),
            Int64(self.scores_off),
            Int32(self.local_width),
            Int64(self.state.data_ptr()),
            Int32(self.rows_max),
            Int32(self.max_spin),
            _stream(),
        )

    def exchange(
        self, local_topk: torch.Tensor, kv_lens: torch.Tensor, next_n: int, out: torch.Tensor
    ) -> None:
        """The three launches of one call (a collective: every rank of the group makes the same calls)."""
        rows = out.shape[0]
        if rows == 0:
            return
        self.ladder(local_topk, kv_lens, next_n)
        self.push(rows, kv_lens, next_n)
        self.merge(out, kv_lens, next_n)

    def publish(self, local_topk: torch.Tensor, kv_lens: torch.Tensor, next_n: int) -> None:
        """Write this peer's candidate packets and certificate for an ordered receive."""
        _publish_launch(self.world, self.local_k, self.mc != 0)(
            Int32(local_topk.shape[0]),
            Int64(local_topk.data_ptr()),
            Int64(self.base + self.scores_off),
            Int32(self.local_width),
            Int64(kv_lens.data_ptr()),
            Int32(next_n),
            Int64(self.mc),
            Int64(self.peers.data_ptr()),
            Int64(self.hdr_off),
            Int64(self.cand_off),
            Int64(self.state.data_ptr()),
            Int32(self.rows_max),
            Int32(self.rank),
            _stream(),
        )

    def exchange_oneshot_remap(
        self,
        local_topk: Optional[torch.Tensor],
        local_logits: Optional[torch.Tensor],
        kv_lens: torch.Tensor,
        next_n: int,
        rows_out: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        layer_id: int,
        stride_factor: int,
        *,
        pre_pushed: bool = False,
        ordered: Optional[bool] = None,
        stage_winners: bool = False,
        ordered_before: int = 0,
        vote_on_arrival: bool = False,
        rank_tile: bool = False,
    ) -> torch.Tensor:
        """Single-launch 1-shot MNNVL multicast exchange + exact merge + KV-pool remap.

        Reuses the same Lamport multicast workspace, slot parity (``state[0]``), and sentinel
        re-arming as :meth:`exchange`, so 1-shot and 3-launch calls can alternate freely on one
        workspace.

        When ``pre_pushed=True``, candidates and headers were already multicast/LL64-pushed from
        the local Top-L producer epilogue or :meth:`publish` and ``local_topk`` may be ``None``. When ``ordered`` is
        ``None``, it follows :func:`key_shard_oneshot_ordered` (default ``False``, emitting the
        exact FP32 Top-2048 set in deterministic rank-major order across all TP ranks).
        """
        rows = rows_out.shape[0]
        if rows == 0:
            return rows_out
        if block_size <= 0 or (block_size & (block_size - 1)):
            raise ValueError(f"block_size must be a power of two, got {block_size}")
        if local_logits is None:
            local_logits = self.local_logits[:rows]
        if pre_pushed:
            assert self.world * self.local_k <= _ONESHOT_REG_KEY_CAP
            local_topk_ptr = 0
        else:
            assert (
                local_topk is not None
                and local_topk.shape == (rows, self.local_k)
                and local_topk.is_contiguous()
                and local_topk.dtype == torch.int32
            )
            local_topk_ptr = local_topk.data_ptr()
        assert (
            rows <= self.rows_max
            and local_logits.dtype == torch.float32
            and local_logits.dim() == 2
            and local_logits.shape[0] >= rows
            and local_logits.stride(1) == 1
            and local_logits.data_ptr() == self.base + self.scores_off
            and (rows <= 1 or local_logits.stride(0) == self.local_width)
            and kv_lens.dtype == torch.int32
            and rows_out.shape[1] == self.top_k
            and rows_out.stride(1) == 1
            and rows_out.dtype == torch.int32
            and rows_out.data_ptr() % 16 == 0
            and (rows <= 1 or rows_out.stride(0) % 4 == 0)
            and block_table.dtype == torch.int32
            and block_table.dim() == 2
            and block_table.stride(1) == 1
            and self.world * self.local_k >= TOPK
        )
        use_ordered = key_shard_oneshot_ordered() if ordered is None else bool(ordered)
        shift = block_size.bit_length() - 1
        _oneshot_remap_launch(
            self.world,
            self.local_k,
            self.mc != 0,
            pre_pushed=bool(pre_pushed),
            ordered=use_ordered,
            stage_winners=stage_winners and not use_ordered,
            ordered_before=ordered_before,
            vote_on_arrival=vote_on_arrival,
            rank_tile=rank_tile,
        )(
            Int32(rows),
            Int64(local_topk_ptr),
            Int64(local_logits.data_ptr()),
            Int32(local_logits.stride(0) if rows > 1 else local_logits.shape[1]),
            Int64(kv_lens.data_ptr()),
            Int32(next_n),
            Int64(rows_out.data_ptr()),
            Int32(rows_out.stride(0) if rows > 1 else self.top_k),
            Int64(block_table.data_ptr()),
            Int32(block_table.stride(0)),
            Int32(block_table.shape[1]),
            Int32(shift),
            Int32(block_size - 1),
            Int64(stride_factor),
            Int64(layer_id * block_size),
            Int64(self.base),
            Int64(self.mc),
            Int64(self.peers.data_ptr()),
            Int64(self.hdr_off),
            Int64(self.cand_off),
            Int64(self.scores_off),
            Int32(self.local_width),
            Int64(self.state.data_ptr()),
            Int32(self.rows_max),
            Int32(self.rank),
            Int32(self.max_spin),
            _stream(),
        )
        return rows_out


_PRUNED_EXCHANGES: dict = {}


def get_key_shard_pruned_exchange(
    mapping, rows_max: int, top_k: int, local_width: int, local_k: int
) -> KeyShardPrunedExchange:
    """The TP group's pruned-exchange workspace (collective on first use; call outside CUDA graph capture)."""
    key = (mapping.tp_size, mapping.tp_rank, mapping.pp_rank, rows_max, top_k, local_width, local_k)
    ex = _PRUNED_EXCHANGES.get(key)
    if ex is not None:
        return ex
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    granularity = 1 << 21
    size = KeyShardPrunedExchange.bytes_needed(rows_max, mapping.tp_size, local_k, local_width)
    size = -(-size // granularity) * granularity
    comm = _get_mnnvl_workspace_comm(mapping)
    error = None
    try:
        use_fabric_handle = (
            os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1" or mapping.is_multi_node()
        )
        handle = _make_mnnvl_mcast_buffer(comm, size, mapping, use_fabric_handle)
        buffers = [handle.get_uc_buffer(r, (size,), torch.uint8, 0) for r in range(mapping.tp_size)]
        mc = handle.get_mc_buffer((size,), torch.uint8, 0).data_ptr()
        ex = KeyShardPrunedExchange(
            buffers, mapping.tp_rank, rows_max, top_k, local_width, local_k, mc=mc
        )
        ex.rearm()
        torch.cuda.synchronize()
    except (RuntimeError, ValueError) as exc:
        error = exc
    # Every rank has emptied its buffer before any peer sends into it.
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError("key-shard pruned exchange workspace setup failed on a peer") from error
    ex.handle = handle
    ex.comm = comm
    _PRUNED_EXCHANGES[key] = ex
    return ex


__all__ = [
    "ENV_KEY_SHARD_EPILOGUE_PUSH",
    "ENV_KEY_SHARD_ONESHOT",
    "ENV_KEY_SHARD_ONESHOT_MAX_ROWS",
    "ENV_KEY_SHARD_ONESHOT_ORDERED",
    "KeyShardPrunedExchange",
    "NUM_SLOTS",
    "ONESHOT_MAX_ROWS",
    "OneShotKeyShardMergeRemapKernel",
    "P",
    "SENTINEL",
    "TOKENS_PER_BLOCK",
    "get_key_shard_pruned_exchange",
    "key_shard_epilogue_push_enabled",
    "key_shard_oneshot_enabled",
    "key_shard_oneshot_ordered",
    "oneshot_smem_layout",
]
