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
# =============================================================================
# Last-dim all-gather of small bf16 shards into bf16 rows with one-hop tagged words (LL): CTM (prims/cute) kernel
# =============================================================================
#
# Every rank r holds shard_r, bf16 [rows, S]. Every rank writes out[i, r S + j] = shard_r[i, j] for every rank r, row i
# < rows, column j < S, i.e. torch.cat(all_gather(shard), -1) in bf16, every bit pattern kept.
#
# Unlike allgather_cast (data, then a release flag per CTA, then the reader's acquire poll: three dependent NVLink
# trips), each bf16 element travels in its own 32-bit word together with the call's tag:
#   word = bf16 << 16 | (epoch + 1) & 0xFFFF
# A 32-bit store is single-copy atomic, so a reader that sees the tag in a word also sees that word's value: the
# reader polls its own copy of the data itself, one trip after the writer's multimem store. No bit pattern is
# reserved (the tag is a separate half-word).
#
# Geometry: G CTAs of 256 threads, threads strided over the work. Push: this rank's [cap_rows, S] slot as tagged words
# (8 bf16 = 16 bytes of shard -> two 16-byte multimem stores) into slot [buffer][rank] of every rank's workspace; rows
# past `rows` up to `cap_rows` carry the tag with a zero value, so every call rewrites its whole slot and a word's
# stale tag is always the one of the call three epochs back (never equal to the current one, 16-bit wrap included).
# Own columns are copied from the input. Peers: each 16-byte vector (4 words) of a peer's slot is polled until its
# four tags are the call's, then its four values are stored.
#
# ORDERING (as allgather_cast): every call must start after the previous call on its rank completed (the kernel waits
# on its predecessor grid before anything else and is launched after it in stream order). Buffers: 3 rotating
# buffers, call n using buffer n % 3. Rank r's call n + 3 rewrites the buffer that rank q reads in call n only after
# r's call n + 2 completed, which read q's words of call n + 2, which q pushes after its call n + 1 (and so n)
# completed.
#
# flags (rank-local int32): [0] epoch of this call, [1] CTAs arrived, [4] debug code, [5] debug detail. The last CTA to
# arrive advances the epoch. A poll that waits longer than POLL_TIMEOUT_NS writes the debug words and traps instead
# of hanging.
# =============================================================================
"""CTM bf16 last-dim all-gather of small shards over a multicast NVLink workspace with tagged words (one trip)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from .allgather_cast_kernel import _atomic_add_acq_rel, _globaltimer, _multimem_st_v4, _trap

THREADS = 256
BUFFERS = 3
FLAG_WORDS = 8
POLL_TIMEOUT_NS = 30_000_000_000  # 30 s: far past any straggler, short of a hung job
DEBUG_POLL = 3
TAG_MASK = 0xFFFF
# The epoch wraps here instead of at the int32 limit: a multiple of BUFFERS whose tags run on without a repeat, so the
# buffer rotation and the tag sequence both continue across the wrap.
EPOCHS = BUFFERS * (TAG_MASK + 1)
HI_MASK = -65536  # 0xFFFF0000
LO_MASK = 0xFFFF


def slot_words(cap_rows: int, shard: int) -> int:
    """Int32 words of one rank's slot in one buffer: one tagged word per bf16 element."""
    return cap_rows * shard


def workspace_words(cap_rows: int, shard: int, world: int) -> int:
    """Int32 words of the multicast workspace: the rotating buffers only (no flags)."""
    return BUFFERS * world * slot_words(cap_rows, shard)


@cute.kernel
def allgather_ll_kernel(
    shard: cutlass.Array,  # int32 words of bf16 [rows, S]: this rank's shard
    out: cutlass.Array,  # int32 words of bf16 [rows, world * S], out
    buf_uc: cutlass.Array,  # int32 words: this rank's workspace
    buf_mc: cutlass.Array,  # int32 words: its multicast mapping
    flags: cutlass.Array,  # int32 [FLAG_WORDS], rank-local
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],  # S
    world: cutlass.Constexpr[int],
):
    slot = cap_rows * shard_cols
    n_push = cap_rows * shard_cols // 8  # 16-byte shard vectors (8 bf16) of the whole slot
    n_own = rows * shard_cols // 8
    n_peer = rows * shard_cols // 4  # 16-byte tagged vectors (4 words) of one peer's rows
    out_row_words = world * shard_cols // 2
    stride = grid * THREADS

    tx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    gid = cta * cutlass.Int32(THREADS) + tx
    s_epoch = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)

    # The shard is the previous kernel's output and the epoch the previous call's: both after the grid wait.
    prims.griddepcontrol(prims.GridDepAction.WAIT)
    if tx == 0:
        s_epoch.store(flags.load(idx=0, is_volatile=True), idx=0)
    prims.barrier_cta_sync(0)
    epoch = s_epoch.load(idx=0)
    target = (epoch + cutlass.Int32(1)) % cutlass.Int32(EPOCHS)
    tag = target & cutlass.Int32(TAG_MASK)
    buf_base = (epoch % cutlass.Int32(BUFFERS)) * cutlass.Int32(world * slot)

    # Push: 8 bf16 of this rank's shard -> 8 tagged words in every rank's slot [buffer][rank] (zero past `rows`).
    mine = buf_base + rank * cutlass.Int32(slot)
    v = gid
    while v < cutlass.Int32(n_push):
        w0 = cutlass.Int32(0)
        w1 = cutlass.Int32(0)
        w2 = cutlass.Int32(0)
        w3 = cutlass.Int32(0)
        if v < cutlass.Int32(n_own):
            got = shard.load(idx=v * cutlass.Int32(4), vector_size=4, alignment=16)
            w0 = cutlass.Int32(got[0])
            w1 = cutlass.Int32(got[1])
            w2 = cutlass.Int32(got[2])
            w3 = cutlass.Int32(got[3])
        dst = mine + v * cutlass.Int32(8)
        _multimem_st_v4(
            buf_mc.data_ptr(dst).toint(),
            cutlass.Int32(w0 << cutlass.Int32(16)) | tag, cutlass.Int32(w0 & cutlass.Int32(HI_MASK)) | tag,
            cutlass.Int32(w1 << cutlass.Int32(16)) | tag, cutlass.Int32(w1 & cutlass.Int32(HI_MASK)) | tag,
        )  # fmt: skip
        _multimem_st_v4(
            buf_mc.data_ptr(dst + cutlass.Int32(4)).toint(),
            cutlass.Int32(w2 << cutlass.Int32(16)) | tag, cutlass.Int32(w2 & cutlass.Int32(HI_MASK)) | tag,
            cutlass.Int32(w3 << cutlass.Int32(16)) | tag, cutlass.Int32(w3 & cutlass.Int32(HI_MASK)) | tag,
        )  # fmt: skip
        v += cutlass.Int32(stride)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)

    # This rank's own columns, straight from the input while the peers' words are in flight.
    v = gid
    while v < cutlass.Int32(n_own):
        got = shard.load(idx=v * cutlass.Int32(4), vector_size=4, alignment=16)
        e = v * cutlass.Int32(8)
        row = e // cutlass.Int32(shard_cols)
        col = e - row * cutlass.Int32(shard_cols)
        word = row * cutlass.Int32(out_row_words) + (
            rank * cutlass.Int32(shard_cols) + col
        ) // cutlass.Int32(2)
        out.store(
            (
                cutlass.Int32(got[0]),
                cutlass.Int32(got[1]),
                cutlass.Int32(got[2]),
                cutlass.Int32(got[3]),
            ),
            idx=word,
            alignment=16,
        )
        v += cutlass.Int32(stride)

    # Peers: poll each tagged vector in this rank's own copy until its four tags are the call's.
    for r in cutlass.range_constexpr(world):
        if cutlass.Int32(r) != rank:
            src = buf_base + cutlass.Int32(r * slot)
            u = gid
            while u < cutlass.Int32(n_peer):
                addr = src + u * cutlass.Int32(4)
                got = buf_uc.load(idx=addr, vector_size=4, alignment=16, is_volatile=True)
                g0 = cutlass.Int32(got[0])
                g1 = cutlass.Int32(got[1])
                g2 = cutlass.Int32(got[2])
                g3 = cutlass.Int32(got[3])
                miss = ((g0 ^ tag) | (g1 ^ tag) | (g2 ^ tag) | (g3 ^ tag)) & cutlass.Int32(TAG_MASK)
                start = _globaltimer()
                while miss != cutlass.Int32(0):
                    if _globaltimer() - start > cutlass.Int64(POLL_TIMEOUT_NS):
                        flags.store(cutlass.Int32(DEBUG_POLL), idx=4)
                        flags.store(cutlass.Int32(r * 65536) + cta, idx=5)
                        _trap()
                    got = buf_uc.load(idx=addr, vector_size=4, alignment=16, is_volatile=True)
                    g0 = cutlass.Int32(got[0])
                    g1 = cutlass.Int32(got[1])
                    g2 = cutlass.Int32(got[2])
                    g3 = cutlass.Int32(got[3])
                    miss = ((g0 ^ tag) | (g1 ^ tag) | (g2 ^ tag) | (g3 ^ tag)) & cutlass.Int32(
                        TAG_MASK
                    )
                e = u * cutlass.Int32(4)
                row = e // cutlass.Int32(shard_cols)
                col = e - row * cutlass.Int32(shard_cols)
                word = (
                    row * cutlass.Int32(out_row_words)
                    + cutlass.Int32(r * shard_cols // 2)
                    + col // cutlass.Int32(2)
                )
                lo = (g1 & cutlass.Int32(HI_MASK)) | (
                    (g0 >> cutlass.Int32(16)) & cutlass.Int32(LO_MASK)
                )
                hi = (g3 & cutlass.Int32(HI_MASK)) | (
                    (g2 >> cutlass.Int32(16)) & cutlass.Int32(LO_MASK)
                )
                out.store((lo, hi), idx=word, alignment=8)
                u += cutlass.Int32(stride)

    # Every CTA read the epoch before arriving; the last one advances it for the next call.
    prims.barrier_cta_sync(0)
    if tx == 0:
        arrived = _atomic_add_acq_rel(flags.data_ptr(1).toint(), cutlass.Int32(1))
        if arrived == cutlass.Int32(grid - 1):
            flags.store(cutlass.Int32(0), idx=1)
            flags.store(target, idx=0)


@cute.jit
def allgather_ll(
    shard: cute.Tensor,
    out: cute.Tensor,
    buf_uc: cute.Tensor,
    buf_mc: cute.Tensor,
    flags: cute.Tensor,
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],
    world: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    allgather_ll_kernel(shard, out, buf_uc, buf_mc, flags, rank, grid, rows, cap_rows, shard_cols, world).launch(
        grid=[grid, 1, 1],
        block=[THREADS, 1, 1],
        stream=stream,
        use_pdl=use_pdl,
    )  # fmt: skip
