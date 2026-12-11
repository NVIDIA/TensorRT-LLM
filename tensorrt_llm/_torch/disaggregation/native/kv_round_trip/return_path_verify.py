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
"""Content check of the returns (``TRTLLM_KV_ROUND_TRIP_VERIFY`` ``sample`` or ``all`` only; debug).

The GEN side hashes a sample of the returned full-attention blocks out of its own pages when it sends the
READY, and appends the hashes to the READY tail; the CTX side hashes the same bytes in its destination pages
once the copy landed, and a return whose hashes differ is reported FAILED (``verify_content``).

Hash. The pages are read as 8-byte words; each word ``w`` sitting at GEN address ``a`` contributes
``mix(w, a)`` and an entry's hash is the wrapping 64-bit sum of its words. The GEN reads word ``a`` at ``a``;
the CTX reads the word that the copy put at the destination of ``a`` and keys it with ``a`` (``src_ptrs`` of
the return meta). The sum is additive over disjoint byte ranges and keyed by the source position, so a CTX
rank that receives only some of a GEN page (other pipeline stages' layers) checks the entries it fully
received, and a byte landed at the wrong place changes the hash.

Entries. One per (sampled block, pool, byte range the full-attention layer group holds in the slot), from
``Sender.round_trip_fa_pool_layout``. A CTX rank checks an entry only when its fragments of the flow cover every byte
of it. Each entry spans all of a GEN rank's heads of one (layer, K/V), so a CTX rank that receives only part of
that range (its attention TP is wider than the GEN's, non-MLA) gets every entry in part: such entries are
counted ``verify_content_partial`` and nothing of the flow is checked. Pipeline stage subsets of the layers and
CTX ranks that receive a GEN rank's heads whole are checked.

Sample. ``KvRoundTripConfig.verify_blocks`` blocks per return (``sample``: ``config.VERIFY_SAMPLE_BLOCKS`` = 4;
``all``: -1, every block), evenly spread over the prompt blocks with a page. ``sample`` gives probabilistic
coverage only (a corruption in an unsampled block is not seen); a bitwise check of whole returns needs
``all``. The last prompt block is hashed unless the READY is early and a later decode step may still write it.
Decode steps write only token positions at or past the request's current length less one, so the block is
stable once that position is past the block's end (``ReturnRequest.last_block_stable``), and always when the
prompt fills it. An unstable last block is listed in the tail without a hash (its entries are "unhashed"): the
copy may carry a decode write into the block's slots past the prompt, which the context side never reads, so
the block cannot be compared whole, and its prompt bytes are left unchecked (counted, not failed).

Accounting (CTX side, per planned flow, when the plan is made). Every fragment byte of a flow falls in exactly
one of: a fully covered hashed entry (hashed at the land, ``verify_content_bytes``), a hashed entry covered in
part (``verify_content_partial`` entries, ``verify_content_partial_bytes``), an unhashed last-block entry
(``verify_content_last_block_flows`` flows, ``verify_content_last_block_bytes``), or no entry at all. Under
``all`` the last class is empty by construction (every held byte range of every prompt block with a page is an
entry, and the fragments read only held ranges of prompt blocks), so it is counted
``verify_content_unentered_flows`` / ``_bytes`` and logged: a nonzero value is a defect of the check, not a
benign case. A flow with no fully covered hashed entry is not checked; it is counted
``verify_content_uncovered_last_block`` when all its bytes are those of an unhashed last block (a return that
moved the last prompt block alone), else ``verify_content_uncovered``.

Failures. A mismatch, and a CTX hash that cannot be computed (``verify_content_errors``), report the return
FAILED (``verify_content`` / ``verify_content_error``). The other outcomes are counters only, and the return
stays as the engine reported it: ``verify_content_no_tail`` (the READY carried no hashes: the GEN runs without
VERIFY, without its pool layout, or its hash failed), the accounting counters above and, GEN side,
``verify_content_no_layout`` / ``verify_content_unsampled`` / ``verify_content_last_block_unhashed``. A VERIFY
run therefore shows that returns were checked only when ``verify_content_flows`` > 0 and
``verify_content_errors`` == 0; under ``all``, every landed byte was checked only when, in addition,
``verify_content_partial``, ``verify_content_last_block_flows``, ``verify_content_unentered_flows`` and
``verify_content_uncovered`` are 0 (``verify_content_uncovered_last_block`` <= ``_last_block_flows``).

Cost (VERIFY on only). GEN: one synchronous hash of ``blocks x slot bytes`` per READY on the executor thread,
on its current stream (so it also waits for the forward work queued before it). CTX: one synchronous hash of
the same bytes per landed return on the thread that polls the transport (the executor). Transient device
memory is about 64 to 100 bytes per hashed word for at most ``_CHUNK_WORDS`` words per batch (64 to 100 MiB);
a batch that does not fit (the device's caching allocator at its limit) is hashed on the host from one
device-to-host copy per piece instead, with the same result. The process then hashes every later batch of that
device on the host: a failed allocation makes the caching allocator synchronize the device and free its cached
blocks, which stalls the forward work of a serving process, so it is tried once per device only.
READY grows by 32 bytes per entry, one entry per (block, layer, K/V) held by the GEN rank: with 30 entries per
block, about 4 KB with ``sample`` and about 4 MB for a 4,096-block prompt with ``all``. Timing of VERIFY runs
(deadlines, away TTL) therefore differs from VERIFY-off runs.
"""

import ctypes
import dataclasses
import struct
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

WORD = 8
_CHUNK_WORDS = 1 << 20
_C1 = 0x7FB5D329728EA185
_C2 = 0x5851F42D4C957F2D
_MASK33 = (1 << 33) - 1
_MASK35 = (1 << 35) - 1

# READY tail block: entries (the hashed ones, then the unhashed ones), then the trailer (entry count, unhashed
# entry count, flags, magic) at the very end.
_TRAILER = struct.Struct("<IHHQ")
_MAGIC = 0x4B31_5643_4E54_0002
# Trailer flag: every prompt block with a page is an entry (``verify_blocks`` -1, ``all``).
FLAG_ALL = 1
ENTRY_DTYPE = np.dtype([("ordinal", "<i8"), ("addr", "<i8"), ("size", "<i8"), ("hash", "<u8")])

# (slot-0 base address, slot stride, slot bytes, held byte ranges of the slot) per pool.
PoolLayout = Sequence[Tuple[int, int, int, Sequence[Tuple[int, int]]]]


# ---- hash ----------------------------------------------------------------------------------------------

# Devices on which a hash batch's temporaries did not fit; their later batches are hashed on the host.
_no_device_room: set = set()


def _mix_np(w: np.ndarray, k: np.ndarray) -> np.ndarray:
    x = w ^ (k * np.uint64(_C1))
    x ^= x >> np.uint64(31)
    x *= np.uint64(_C2)
    x ^= x >> np.uint64(29)
    return x


def _mix_torch(w: Any, k: Any) -> Any:
    """``_mix_np`` on int64 tensors: the same bits (wrapping products, shifts made logical by the masks)."""
    x = w ^ (k * _C1)
    x = x ^ ((x >> 31) & _MASK33)
    x = x * _C2
    return x ^ ((x >> 29) & _MASK35)


def _split_long(read, key, sizes, groups) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pieces of at most ``_CHUNK_WORDS`` words (a split piece keeps its group; the keys follow the bytes)."""
    cap = _CHUNK_WORDS * WORD
    n_sub = np.maximum(1, -(-sizes // cap))
    if np.all(n_sub == 1):
        return read, key, sizes, groups
    idx = np.repeat(np.arange(sizes.size), n_sub)
    part = np.arange(idx.size) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
    off = part * cap
    return (
        read[idx] + off,
        key[idx] + off,
        np.minimum(sizes[idx] - off, cap),
        groups[idx],
    )


def _batches(sizes: np.ndarray) -> List[Tuple[int, int]]:
    """Consecutive piece ranges of at most ``_CHUNK_WORDS`` words each (a piece is never larger)."""
    out, start, acc = [], 0, 0
    for i, z in enumerate((sizes // WORD).tolist()):
        if acc and acc + z > _CHUNK_WORDS:
            out.append((start, i))
            start, acc = i, 0
        acc += z
    if start < sizes.size:
        out.append((start, int(sizes.size)))
    return out


def _mix_add(words: np.ndarray, key, nw, first, intra, groups, out: np.ndarray) -> None:
    """Add the hashes of the pieces' ``words`` (concatenated in piece order) to their groups in ``out``."""
    keys = (np.repeat(key, nw) + intra * WORD).astype(np.uint64)
    h = _mix_np(words, keys)
    per_piece = np.add.reduceat(h, first)
    np.add.at(out, groups, per_piece)


def _host_batch(read, key, sizes, groups, out: np.ndarray) -> None:
    base = int(read.min())
    span = (int((read + sizes).max()) - base) // WORD
    # A flat word view over the pieces' address span; only the pieces' own words are read.
    view = np.ctypeslib.as_array((ctypes.c_uint64 * span).from_address(base))
    nw = sizes // WORD
    first = np.cumsum(nw) - nw
    intra = np.arange(int(nw.sum()), dtype=np.int64) - np.repeat(first, nw)
    idx = np.repeat((read - base) // WORD, nw) + intra
    _mix_add(view[idx], key, nw, first, intra, groups, out)


def _device_batch_on_host(read, key, sizes, groups, out: np.ndarray, device: int) -> None:
    """``_device_batch`` without device scratch memory: each piece is copied to host memory and hashed there.

    Used when the device has no room for the batch's temporaries (a generation server's caching allocator at
    its limit); the hash is the same, the cost is one device-to-host copy per piece.
    """
    import torch

    nw = sizes // WORD
    first = np.cumsum(nw) - nw
    total = int(nw.sum())
    words = np.empty(total, dtype=np.uint64)
    host = torch.from_numpy(words.view(np.int64))
    for i in range(int(sizes.size)):
        piece = torch.as_tensor(_CudaSpan(int(read[i]), int(nw[i])))
        if piece.device != torch.device("cuda", int(device)):
            raise ValueError(
                f"hash pieces: memory at {int(read[i]):#x} is on {piece.device}, not cuda:{device}"
            )
        host[int(first[i]) : int(first[i] + nw[i])].copy_(piece)
    intra = np.arange(total, dtype=np.int64) - np.repeat(first, nw)
    _mix_add(words, key, nw, first, intra, groups, out)


class _CudaSpan:
    """``__cuda_array_interface__`` of int64 words over a device address span."""

    def __init__(self, base: int, nwords: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nwords),),
            "typestr": "<i8",
            "data": (int(base), False),
            "version": 3,
            "strides": None,
        }


def _device_batch(read, key, sizes, groups, out: np.ndarray, device: int) -> None:
    import torch

    dev = torch.device("cuda", int(device))
    base = int(read.min())
    span = (int((read + sizes).max()) - base) // WORD
    # A flat word view over the pieces' address span; only the pieces' own words are read.
    view = torch.as_tensor(_CudaSpan(base, span))
    if view.device != dev:
        raise ValueError(f"hash pieces: memory at {base:#x} is on {view.device}, not {dev}")
    nw_np = sizes // WORD
    total = int(nw_np.sum())
    nw = torch.from_numpy(nw_np).to(dev)
    first = torch.repeat_interleave(torch.cumsum(nw, 0) - nw, nw, output_size=total)
    intra = torch.arange(total, dtype=torch.int64, device=dev) - first
    start = torch.repeat_interleave(
        torch.from_numpy((read - base) // WORD).to(dev), nw, output_size=total
    )
    keys = (
        torch.repeat_interleave(torch.from_numpy(key).to(dev), nw, output_size=total) + intra * WORD
    )
    grp = torch.repeat_interleave(torch.from_numpy(groups).to(dev), nw, output_size=total)
    h = _mix_torch(view[start + intra], keys)
    acc = torch.zeros(out.size, dtype=torch.int64, device=dev).index_add_(0, grp, h)
    out += acc.cpu().numpy().view(np.uint64)


def hash_pieces(
    read_ptrs, key_ptrs, sizes, groups, n_groups: int, device: Optional[int] = None
) -> np.ndarray:
    """Per-group content hash (uint64 [n_groups]) of byte pieces: piece ``i`` reads ``sizes[i]`` bytes at
    ``read_ptrs[i]`` and keys its words from ``key_ptrs[i]`` on. ``device`` None reads host memory, else the
    memory of that CUDA device (synchronously, on the current stream).

    Raises:
        ValueError: an address or size is not a multiple of 8 bytes, or a size is negative.
    """
    read = np.asarray(read_ptrs, dtype=np.int64).reshape(-1)
    key = np.asarray(key_ptrs, dtype=np.int64).reshape(-1)
    sizes = np.asarray(sizes, dtype=np.int64).reshape(-1)
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    if not (read.size == key.size == sizes.size == groups.size):
        raise ValueError("hash pieces: arrays differ in length")
    out = np.zeros(int(n_groups), dtype=np.uint64)
    keep = sizes > 0
    if np.any(sizes < 0):
        raise ValueError("hash pieces: negative size")
    read, key, sizes, groups = read[keep], key[keep], sizes[keep], groups[keep]
    if not sizes.size:
        return out
    if np.any((read | key | sizes) % WORD):
        raise ValueError("hash pieces: addresses and sizes must be multiples of 8 bytes")
    if groups.min() < 0 or groups.max() >= n_groups:
        raise ValueError("hash pieces: group out of range")
    read, key, sizes, groups = _split_long(read, key, sizes, groups)
    if device is None:
        for a, b in _batches(sizes):
            _host_batch(read[a:b], key[a:b], sizes[a:b], groups[a:b], out)
        return out
    import torch

    device = int(device)
    with torch.cuda.device(device):
        for a, b in _batches(sizes):
            part = np.zeros_like(out)
            batch = (read[a:b], key[a:b], sizes[a:b], groups[a:b], part, device)
            if device in _no_device_room:
                _device_batch_on_host(*batch)
            else:
                try:
                    _device_batch(*batch)
                except torch.cuda.OutOfMemoryError:
                    _no_device_room.add(device)
                    part[:] = 0
                    _device_batch_on_host(*batch)
            out += part
    return out


def device_has_room(device: int) -> bool:
    """False once a hash batch's temporaries did not fit on ``device`` (its batches are then hashed on the host)."""
    return int(device) not in _no_device_room


# ---- GEN side ------------------------------------------------------------------------------------------


def sample_ordinals(
    fa_pages: Optional[np.ndarray], n_prompt_blocks: int, k: int, include_last: bool = False
) -> np.ndarray:
    """``k`` block ordinals (all with ``k`` = -1) evenly spread over the prompt blocks that have a page, the
    last prompt block only with ``include_last``; first and last eligible ordinals included."""
    if fa_pages is None or k == 0:
        return np.zeros(0, np.int64)
    n = int(n_prompt_blocks) if include_last else int(n_prompt_blocks) - 1
    pages = np.asarray(fa_pages, dtype=np.int64)[: max(0, n)]
    eligible = np.flatnonzero(pages >= 0).astype(np.int64)
    if k < 0 or eligible.size <= k:
        return eligible
    pick = np.unique(np.round(np.linspace(0, eligible.size - 1, k)).astype(np.int64))
    return eligible[pick]


def gen_entries(
    layout: PoolLayout, fa_pages: np.ndarray, ordinals: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ordinal, address, size)`` of every held byte range of every pool slot of the sampled blocks."""
    pages = np.asarray(fa_pages, dtype=np.int64)[np.asarray(ordinals, dtype=np.int64)]
    ords, addrs, sizes = [], [], []
    for base, stride, _slot_bytes, held in layout:
        if not held:
            continue
        rng = np.asarray(held, dtype=np.int64).reshape(-1, 2)
        slot = int(base) + pages * int(stride)
        addrs.append((slot[:, None] + rng[None, :, 0]).reshape(-1))
        sizes.append(np.broadcast_to(rng[:, 1] - rng[:, 0], (pages.size, rng.shape[0])).reshape(-1))
        ords.append(np.repeat(np.asarray(ordinals, dtype=np.int64), rng.shape[0]))
    if not addrs:
        z = np.zeros(0, np.int64)
        return z, z, z
    return np.concatenate(ords), np.concatenate(addrs), np.concatenate(sizes)


def pack_tail(ordinals, addrs, sizes, hashes, unhashed=None, flags: int = 0) -> bytes:
    """The READY tail block: the hashed entries, then ``unhashed`` = ``(ordinals, addrs, sizes)`` (or None),
    listed without a hash; ``flags``: ``FLAG_ALL`` when every prompt block with a page is an entry."""
    uo, ua, uz = (np.zeros(0, np.int64),) * 3 if unhashed is None else unhashed
    n_h, n_u = len(ordinals), len(uo)
    if n_u > 0xFFFF:
        raise ValueError(f"content tail: {n_u} unhashed entries")
    e = np.zeros(n_h + n_u, dtype=ENTRY_DTYPE)
    e["ordinal"] = np.concatenate([np.asarray(ordinals, np.int64), np.asarray(uo, np.int64)])
    e["addr"] = np.concatenate([np.asarray(addrs, np.int64), np.asarray(ua, np.int64)])
    e["size"] = np.concatenate([np.asarray(sizes, np.int64), np.asarray(uz, np.int64)])
    e["hash"][:n_h] = hashes
    return e.tobytes() + _TRAILER.pack(len(e), n_u, int(flags), _MAGIC)


def unpack_tail_parts(data: bytes) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """``(hashed entries, unhashed entries, flags)`` of a READY tail block, or None when the tail has none.

    Raises:
        ValueError: the block is malformed.
    """
    if len(data) < _TRAILER.size:
        return None
    n, n_u, flags, magic = _TRAILER.unpack_from(data, len(data) - _TRAILER.size)
    if magic != _MAGIC:
        return None
    body = len(data) - _TRAILER.size
    if body != n * ENTRY_DTYPE.itemsize or n_u > n:
        raise ValueError(f"content tail: {body} bytes for {n} entries ({n_u} unhashed)")
    e = np.frombuffer(data, dtype=ENTRY_DTYPE, count=n)
    return e[: n - n_u], e[n - n_u :], int(flags)


def unpack_tail(data: bytes) -> Optional[np.ndarray]:
    """The hashed entries of a READY tail block, or None when the tail has none.

    Raises:
        ValueError: the block is malformed.
    """
    parts = unpack_tail_parts(data)
    return None if parts is None else parts[0]


def gen_tail(
    layout: PoolLayout,
    fa_pages: Optional[np.ndarray],
    n_prompt_blocks: int,
    k: int,
    device: Optional[int],
    include_last: bool = False,
) -> bytes:
    """The READY tail block of one return (empty when it would list no entry). ``include_last``: the last prompt
    block may be hashed (no decode step writes it any more); without it the block's entries, when it has a page,
    are listed unhashed so that the context side accounts for the bytes it lands unchecked."""
    if fa_pages is None or k == 0:
        return b""
    ords = sample_ordinals(fa_pages, n_prompt_blocks, k, include_last)
    o, a, z = gen_entries(layout, fa_pages, ords)
    unhashed = None
    last = int(n_prompt_blocks) - 1
    pages = np.asarray(fa_pages, dtype=np.int64)
    if not include_last and 0 <= last < pages.size and pages[last] >= 0:
        uo, ua, uz = gen_entries(layout, fa_pages, np.asarray([last], np.int64))
        if uo.size:
            unhashed = (uo, ua, uz)
    if not o.size and unhashed is None:
        return b""
    h = hash_pieces(a, a, z, np.arange(o.size), o.size, device)
    return pack_tail(o, a, z, h, unhashed, FLAG_ALL if k < 0 else 0)


# ---- CTX side ------------------------------------------------------------------------------------------


def split_fragments(
    src, dst, sizes, ent_addr, ent_size
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the return fragments at the entries' bounds (GEN addresses).

    Returns ``(read, key, size, group, covered)``: the pieces (CTX address to read, GEN address of the same
    bytes, bytes, entry index) and the bytes of each entry the fragments cover. Bytes outside every entry are
    not in any piece.

    Raises:
        ValueError: the entries overlap.
    """
    src = np.asarray(src, dtype=np.int64).reshape(-1)
    dst = np.asarray(dst, dtype=np.int64).reshape(-1)
    sizes = np.asarray(sizes, dtype=np.int64).reshape(-1)
    ent_addr = np.asarray(ent_addr, dtype=np.int64).reshape(-1)
    ent_size = np.asarray(ent_size, dtype=np.int64).reshape(-1)
    n_ent = ent_addr.size
    covered = np.zeros(n_ent, np.int64)
    z = np.zeros(0, np.int64)
    if not n_ent or not src.size:
        return z, z, z, z, covered
    order = np.argsort(ent_addr, kind="stable")
    ea = ent_addr[order]
    ee = ea + ent_size[order]
    if np.any(ea[1:] < ee[:-1]):
        raise ValueError("content entries overlap")
    fe = src + sizes
    i0 = np.searchsorted(ee, src, side="right")  # first entry ending after the fragment's start
    i1 = np.searchsorted(ea, fe, side="left")  # entries starting before the fragment's end: [0, i1)
    n_over = np.maximum(i1 - i0, 0)
    total = int(n_over.sum())
    if not total:
        return z, z, z, z, covered
    fi = np.repeat(np.arange(src.size), n_over)
    ei = np.repeat(i0, n_over) + (np.arange(total) - np.repeat(np.cumsum(n_over) - n_over, n_over))
    ps = np.maximum(src[fi], ea[ei])
    pe = np.minimum(fe[fi], ee[ei])
    keep = pe > ps
    fi, ei, ps, pe = fi[keep], ei[keep], ps[keep], pe[keep]
    group = order[ei]
    size = pe - ps
    np.add.at(covered, group, size)
    return dst[fi] + (ps - src[fi]), ps, size, group, covered


@dataclasses.dataclass
class FlowCheck:
    """What the CTX hashes for one flow once its return landed."""

    gen_rank: int
    ordinals: np.ndarray  # per checked entry
    expect: np.ndarray  # uint64 per checked entry
    read: np.ndarray
    key: np.ndarray
    size: np.ndarray
    group: np.ndarray  # index into ``expect``


def ctx_flow_check(
    tail: bytes, gen_rank: int, src, dst, sizes, count: Callable[[str, int], None]
) -> Optional[FlowCheck]:
    """The check of one planned flow from its READY tail block and its return fragments, or None (counted)
    when nothing of it can be checked. Counts the flow's bytes by class (module docstring, "Accounting").

    Raises:
        ValueError: the tail block is malformed or its entries overlap.
    """
    parts = unpack_tail_parts(tail)
    if parts is None:
        count("verify_content_no_tail", 1)
        return None
    ent, unh, flags = parts
    n_h = ent.size
    read, key, size, group, covered = split_fragments(
        src,
        dst,
        sizes,
        np.concatenate([ent["addr"], unh["addr"]]),
        np.concatenate([ent["size"], unh["size"]]),
    )
    cov_h, cov_u = covered[:n_h], covered[n_h:]
    full = cov_h == ent["size"]
    partial = (cov_h > 0) & ~full
    if partial.any():
        count("verify_content_partial", int(partial.sum()))
        count("verify_content_partial_bytes", int(cov_h[partial].sum()))
    last_bytes = int(cov_u.sum())
    if last_bytes:
        count("verify_content_last_block_flows", 1)
        count("verify_content_last_block_bytes", last_bytes)
    unentered = int(np.asarray(sizes, dtype=np.int64).sum()) - int(covered.sum())
    if unentered and flags & FLAG_ALL:
        count("verify_content_unentered_flows", 1)
        count("verify_content_unentered_bytes", unentered)
    if not full.any():
        only_last = last_bytes > 0 and not partial.any() and not (unentered and flags & FLAG_ALL)
        count("verify_content_uncovered_last_block" if only_last else "verify_content_uncovered", 1)
        return None
    remap = np.full(n_h + unh.size, -1, np.int64)
    remap[np.flatnonzero(full)] = np.arange(int(full.sum()))
    sel = remap[group] >= 0
    return FlowCheck(
        gen_rank=int(gen_rank),
        ordinals=np.asarray(ent["ordinal"][full], np.int64),
        expect=np.asarray(ent["hash"][full], np.uint64),
        read=read[sel],
        key=key[sel],
        size=size[sel],
        group=remap[group[sel]],
    )


def ctx_mismatches(check: FlowCheck, device: Optional[int]) -> np.ndarray:
    """Ordinals (sorted, unique) whose landed bytes hash differently from the GEN source."""
    got = hash_pieces(check.read, check.key, check.size, check.group, check.expect.size, device)
    bad = got != check.expect
    return np.unique(check.ordinals[bad])
