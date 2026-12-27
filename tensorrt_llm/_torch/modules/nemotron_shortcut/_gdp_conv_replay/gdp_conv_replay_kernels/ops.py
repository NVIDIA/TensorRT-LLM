# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small CuTe helpers shared by the conv, the GDP and the fused kernel:
- register select: sel;
- word-vector loads and stores at integer addresses: gload / gstore / gstore_l2_hint (global memory, the last with an
  L2 cache policy), gmem_scalar (one typed global scalar), sload / sstore (shared memory);
- cp.async staging (stage_g2s) and TMA tile copies with an optional EVICT_FIRST L2 policy (tma_copy);
- pool tensors: pool_slot / pool_get / pool_set (a slot's block at a 64-bit slot offset);
- index helpers: wide_index, assumed16."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from ._ptx import store_hint

# CUTLASS's CacheHintSm100::EVICT_FIRST (cute/arch/copy_sm90_desc.hpp): the 64-bit L2 cache policy a TMA copy takes.
CACHE_HINT_EVICT_FIRST = 0x12F0000000000000


def sel(pred, a, b, dtype):
    """pred ? a : b, both converted to dtype (one select; no branch)."""
    return dtype(cutlass.select_(pred, dtype(a), dtype(b)))


def gmem_words(address, n):
    """n consecutive 32-bit words at a (4*n)-byte aligned global address: one 64/128-bit vector access."""
    return cute.make_tensor(
        cute.make_ptr(Uint32, address, cute.AddressSpace.gmem, assumed_align=4 * n),
        cute.make_layout(n),
    )


def gload(address, n):
    """Load n words from global memory (one vector global load); returns a list of n Uint32."""
    regs = cute.make_rmem_tensor(cute.make_layout(n), Uint32)
    cute.autovec_copy(gmem_words(address, n), regs)
    return [regs[i] for i in range(n)]


def gstore(address, words):
    """Store a list of words to global memory (one vector global store)."""
    n = len(words)
    regs = cute.make_rmem_tensor(cute.make_layout(n), Uint32)
    for i in range(n):
        regs[i] = words[i]
    cute.autovec_copy(regs, gmem_words(address, n))


def gstore_l2_hint(address, words, policy):
    """gstore, or store_hint when an L2 policy is given (trace-time choice)."""
    if policy is None:
        gstore(address, words)
    else:
        store_hint(address, words, policy)


def smem_words(address, n):
    """n consecutive 32-bit words at a (4*n)-byte aligned shared-memory address."""
    return cute.make_tensor(
        cute.make_ptr(Uint32, address, cute.AddressSpace.smem, assumed_align=4 * n),
        cute.make_layout(n),
    )


def sstore(address, words):
    """Store a list of words to shared memory (one vector shared store)."""
    n = len(words)
    regs = cute.make_rmem_tensor(cute.make_layout(n), Uint32)
    for i in range(n):
        regs[i] = words[i]
    cute.autovec_copy(regs, smem_words(address, n))


def sload(address, n):
    """Load n words from shared memory (one vector shared load); returns a list of n Uint32."""
    regs = cute.make_rmem_tensor(cute.make_layout(n), Uint32)
    cute.autovec_copy(smem_words(address, n), regs)
    return [regs[i] for i in range(n)]


_G2S_MODE = {16: cute.nvgpu.LoadCacheMode.GLOBAL, 8: cute.nvgpu.LoadCacheMode.ALWAYS}


def g2s(nbytes):
    """The non-bulk cp.async GMEM -> SMEM copy atom of `nbytes` (16: .cg, L2 only; 8: .ca, the only form for 8 B)."""
    return cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=_G2S_MODE[nbytes]), Uint32, num_bits_per_copy=8 * nbytes
    )


def stage_g2s(src_address, dst_address, n):
    """cp.async of n 32-bit words (8 or 16 B) from global to shared memory (completes at cp_async_wait_group)."""
    cute.copy(g2s(4 * n), gmem_words(src_address, n), smem_words(dst_address, n))


def gmem_scalar(dtype, address, align):
    """A one-element global tensor of `dtype` at an integer address."""
    return cute.make_tensor(
        cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align),
        cute.make_layout(1),
    )


def wide_index(tensor, index, wide=None):
    """`index` as the leading coordinate of a batch tensor (its row), so that the element offsets of the tensor's
    sub-views and crd2idx are 64-bit when they can reach 2^31: Int64 if the tensor spans >= 2^31 elements, else `index`
    as given. Smaller batches keep Int32 offsets, which cannot overflow and give shorter address math. wide: the
    host's choice (compile-time; host.wide_rows) for a tensor whose batch extent is a run-time value; None takes it from
    the tensor's static layout (cosize). Pool tensors (run-time slot count) use pool_slot."""
    if wide is None:
        wide = cute.cosize(tensor.layout) >= 2**31
    return Int64(index) if wide else index


def pool_slot(tensor, slot):
    """The pool slot's inner-mode view: iterator + Int64(slot) * stride[0] (the slot x slot-stride product in 64 bits,
    once per access; intra-slot offsets stay 32-bit), so a pool of any size and slot stride is addressed correctly and
    the code does not depend on the pool's slot count (a run-time extent). The slot base keeps the pool's 16-B
    alignment (slot strides are 16-B multiples, host.is_slot_dense)."""
    inner = cute.select(tensor.layout, mode=list(range(1, cute.rank(tensor.layout))))
    return cute.make_tensor(
        assumed16(tensor.iterator + Int64(slot) * Int64(tensor.layout.stride[0])), inner
    )


def pool_get(tensor, slot, *rest):
    """tensor[slot, *rest] of a pool tensor (pool_slot addressing)."""
    return pool_slot(tensor, slot)[rest]


def pool_set(tensor, slot, rest, value):
    """tensor[slot, *rest] = value of a pool tensor (pool_slot addressing)."""
    pool_slot(tensor, slot)[rest] = value


def assumed16(pointer):
    """`pointer` is already 16 B aligned; record that (no arithmetic) instead of Pointer.align(16), which emits an
    align-up (p + 15) & ~15 whenever the static alignment is below 16."""
    return cute.make_ptr(pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=16)


def tma_copy(atom, src, dst, mbar=None, evict_first=False):
    """One TMA tile copy (load: src global, dst shared, completing on mbar; store: src shared, dst global). Call it from
    every lane of the issuing warp (no elect_one). evict_first (trace time): the copy carries the EVICT_FIRST L2
    policy."""
    load = isinstance(atom.op, cpasync.CopyBulkTensorTileG2SOp)
    gmem, smem = (src, dst) if load else (dst, src)
    smem_part, gmem_part = cpasync.tma_partition(
        atom, 0, cute.make_layout(1), cute.group_modes(smem, 0), cute.group_modes(gmem, 0)
    )
    # < 2**63: the same bits as a signed Int64
    policy = dict(cache_policy=cutlass.Int64(CACHE_HINT_EVICT_FIRST)) if evict_first else {}
    if load:
        cute.copy(atom, gmem_part, smem_part, tma_bar_ptr=mbar, **policy)
    else:
        cute.copy(atom, smem_part, gmem_part, **policy)
