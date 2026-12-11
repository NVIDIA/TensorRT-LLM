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
"""Device-to-device gather and scatter for KV bounce. It coalesces the scattered fragments into one
contiguous buffer, and the inverse, in a single batched kernel launch, and falls back to a
per-fragment copy loop when Triton or the GPU is unavailable."""

import threading
from dataclasses import dataclass

import numpy as np

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

from tensorrt_llm._utils import CUASSERT, prefer_pinned

try:
    import torch
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # keep importable without GPU or Triton at import time
    _HAVE_TRITON = False

_D2D = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice

# copy in 128-bit elements, the widest per-thread transaction, as two 64-bit words
_ELEM_BYTES = 16

# elements per program; an architecture-agnostic default of about 64 KiB of copy
_BLOCK = 4096
# fixed rather than autotuned, to avoid recompiling per shape on the hot path
_NUM_WARPS = 4
_CHUNK_BYTES = _BLOCK * _ELEM_BYTES

# opt-in receive scatter block (TRTLLM_KV_BOUNCE_RECV_SCATTER_TUNED): 512 elements = 8 KiB per
# program on 2 warps, so a KV page fragment of a few KiB fills its program instead of masking most
# of a 64 KiB one; the send-side gather keeps the default block
_RECV_SCATTER_BLOCK = 512
_RECV_SCATTER_NUM_WARPS = 2


@dataclass
class Plan:
    """One transfer's coalescing plan: the source and destination fragment addresses, their sizes,
    and the total. Both sides walk the fragments in the same order, and the offsets are the running
    sum of the sizes."""

    src_ptrs: np.ndarray  # source fragment addresses
    dst_ptrs: np.ndarray  # destination fragment addresses
    sizes: np.ndarray  # bytes per fragment
    total_size: int  # total bytes; must not exceed the bounce buffer capacity

    @property
    def offsets(self) -> np.ndarray:
        if self.sizes.size == 0:
            return np.zeros(0, dtype=np.int64)
        off = np.empty(self.sizes.size, dtype=np.int64)
        off[0] = 0
        np.cumsum(self.sizes[:-1], out=off[1:])
        return off


if _HAVE_TRITON:

    @triton.jit
    def _batched_copy_kernel(
        dst_ptrs_ptr,  # destination address per fragment
        src_ptrs_ptr,  # source address per fragment
        nvec_ptr,  # 128-bit element count per fragment
        n_frags,  # number of fragments
        BLOCK: tl.constexpr,  # elements copied per program
    ):
        # each program copies one block-sized slice of one fragment
        frag = tl.program_id(0)
        chunk = tl.program_id(1)
        if frag >= n_frags:
            return

        dst_addr = tl.load(dst_ptrs_ptr + frag)
        src_addr = tl.load(src_ptrs_ptr + frag)
        nvec = tl.load(nvec_ptr + frag)

        vec = chunk * BLOCK + tl.arange(0, BLOCK)  # element index within the fragment
        mask = vec < nvec  # masks off the fragment's tail

        # each row is two 64-bit words the compiler coalesces into one 128-bit access
        i64 = vec[:, None] * 2 + tl.arange(0, 2)[None, :]
        m2 = mask[:, None]
        src_i64 = src_addr.to(tl.uint64).to(tl.pointer_type(tl.int64))
        dst_i64 = dst_addr.to(tl.uint64).to(tl.pointer_type(tl.int64))

        vals = tl.load(src_i64 + i64, mask=m2)
        tl.store(dst_i64 + i64, vals, mask=m2)


if _HAVE_TRITON:

    @triton.jit
    def _capped_copy_kernel(
        dst_ptrs_ptr,  # destination address per fragment
        src_ptrs_ptr,  # source address per fragment
        nvec_ptr,  # 128-bit element count per fragment
        n_frags,  # number of fragments
        NUM_PROGRAMS: tl.constexpr,  # grid size; each program strides over the fragments
        BLOCK: tl.constexpr,  # elements copied per inner iteration
    ):
        # a fixed small grid: program p copies fragments p, p + NUM_PROGRAMS, ... whole, so the
        # copy holds only NUM_PROGRAMS CTAs however many fragments there are
        pid = tl.program_id(0)
        lanes = tl.arange(0, BLOCK)
        word = tl.arange(0, 2)[None, :]
        for frag in range(pid, n_frags, NUM_PROGRAMS):
            dst_addr = tl.load(dst_ptrs_ptr + frag)
            src_addr = tl.load(src_ptrs_ptr + frag)
            nvec = tl.load(nvec_ptr + frag)
            src_i64 = src_addr.to(tl.uint64).to(tl.pointer_type(tl.int64))
            dst_i64 = dst_addr.to(tl.uint64).to(tl.pointer_type(tl.int64))
            for start in range(0, nvec, BLOCK):
                vec = start + lanes
                m2 = (vec < nvec)[:, None]
                i64 = vec[:, None] * 2 + word
                vals = tl.load(src_i64 + i64, mask=m2)
                tl.store(dst_i64 + i64, vals, mask=m2)


def _uniform_nelem(sizes: np.ndarray):
    """Return the element counts, the maximum, and whether every fragment is 16-byte aligned, which
    the 128-bit copy requires."""
    if sizes.size == 0:
        return None, 0, False
    if not np.all((sizes % _ELEM_BYTES) == 0):
        return None, 0, False
    nvec = (sizes // _ELEM_BYTES).astype(np.int64)
    return nvec, int(nvec.max()), True


# reusable pinned staging for the metadata copy, one per stream, so the copy is a true async transfer
_meta_lock = threading.Lock()
_meta_buffers = {}  # each stream maps to its pinned host buffer, device buffer, and capacity


def _get_meta_buffers(stream_handle: int, need: int, dev):
    """Return the pinned host and device buffers for the stream, large enough for the request,
    growing them under a lock."""
    with _meta_lock:
        ent = _meta_buffers.get(stream_handle)
        if ent is None or ent[2] < need:
            new_cap = max(need, (ent[2] * 2 if ent else 0), 4096)
            pinned = torch.empty(new_cap, dtype=torch.int64, pin_memory=prefer_pinned())
            devt = torch.empty(new_cap, dtype=torch.int64, device=dev)
            ent = (pinned, devt, new_cap)
            _meta_buffers[stream_handle] = ent
        return ent[0], ent[1]


def _launch_batched_copy(
    dst_addrs: np.ndarray,
    src_addrs: np.ndarray,
    sizes: np.ndarray,
    stream,
    *,
    alloc_on_stream: bool = False,
    block: int = _BLOCK,
    num_warps: int = _NUM_WARPS,
) -> bool:
    """Run the single batched copy on the stream. Returns False when the caller must use the loop
    fallback. ``alloc_on_stream`` allocates the metadata buffers with the stream current, so the
    caching allocator ties the device block to that stream and not to the legacy default stream;
    the non-blocking send stream needs this, the default keeps the legacy allocation site.
    ``block`` (128-bit elements per program) and ``num_warps`` choose the kernel's launch shape;
    every shape copies the same bytes to the same places."""
    if not _HAVE_TRITON or not torch.cuda.is_available():
        return False

    n = int(src_addrs.size)
    if n == 0:
        return True  # nothing to copy, trivially done

    nvec, max_nvec, ok = _uniform_nelem(sizes)
    if not ok or max_nvec == 0:
        return False

    dev = torch.device("cuda", torch.cuda.current_device())
    # pack all three address arrays into one pinned buffer and one async copy, so the kernel is
    # ordered after it
    stream_handle = int(stream)
    if alloc_on_stream:
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_handle)):
            pinned, devt = _get_meta_buffers(stream_handle, 3 * n, dev)
    else:
        pinned, devt = _get_meta_buffers(stream_handle, 3 * n, dev)
    host = pinned.numpy()
    host[:n] = dst_addrs
    host[n : 2 * n] = src_addrs
    host[2 * n : 3 * n] = nvec

    n_chunks = triton.cdiv(max_nvec, block)
    grid = (n, n_chunks)

    # buffer reuse is safe: every caller syncs the stream between calls, so the previous copy and
    # kernel finish before the refill
    ext_stream = torch.cuda.ExternalStream(stream_handle)
    with torch.cuda.stream(ext_stream):
        devt[: 3 * n].copy_(pinned[: 3 * n], non_blocking=True)
        _batched_copy_kernel[grid](
            devt[:n],
            devt[n : 2 * n],
            devt[2 * n : 3 * n],
            n,
            BLOCK=block,
            num_warps=num_warps,
        )
    return True


def _copy_frags(pairs, sizes: np.ndarray, stream) -> None:
    """Fallback used when the batched copy is unavailable: one async copy per fragment."""
    # strict zip: a length mismatch must fail fast rather than silently drop part of the copy
    for (dst, src), n in zip(pairs, sizes, strict=True):
        CUASSERT(cudart.cudaMemcpyAsync(int(dst), int(src), int(n), _D2D, stream))


def gather_contiguous(
    dst_base: int,
    src_ptrs: np.ndarray,
    sizes: np.ndarray,
    offsets: np.ndarray,
    *,
    stream,
    alloc_on_stream: bool = False,
) -> None:
    """Gather each source fragment into its place in the contiguous buffer, asynchronously. The
    caller syncs before issuing the write. ``alloc_on_stream`` is forwarded to the batched copy
    (see _launch_batched_copy)."""
    src_addrs = np.asarray(src_ptrs, dtype=np.int64)
    dst_addrs = np.int64(dst_base) + np.asarray(offsets, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)

    if _launch_batched_copy(dst_addrs, src_addrs, sizes, stream, alloc_on_stream=alloc_on_stream):
        return

    _copy_frags(
        ((int(dst_addrs[k]), int(src_addrs[k])) for k in range(src_addrs.size)),
        sizes,
        stream,
    )


def scatter_contiguous(
    src_base: int,
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
    offsets: np.ndarray,
    *,
    stream,
    tuned: bool = False,
) -> None:
    """The inverse of gather: scatter each piece of the contiguous buffer back to its destination
    fragment, asynchronously. The caller syncs before signaling completion. ``tuned`` launches the
    batched copy with the small receive-scatter block (TRTLLM_KV_BOUNCE_RECV_SCATTER_TUNED); the
    bytes, the stream and the fallback are the same either way."""
    dst_addrs = np.asarray(dst_ptrs, dtype=np.int64)
    src_addrs = np.int64(src_base) + np.asarray(offsets, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)

    if tuned:
        launched = _launch_batched_copy(
            dst_addrs,
            src_addrs,
            sizes,
            stream,
            block=_RECV_SCATTER_BLOCK,
            num_warps=_RECV_SCATTER_NUM_WARPS,
        )
    else:
        launched = _launch_batched_copy(dst_addrs, src_addrs, sizes, stream)
    if launched:
        return

    _copy_frags(
        ((int(dst_addrs[k]), int(src_addrs[k])) for k in range(dst_addrs.size)),
        sizes,
        stream,
    )


# capped copy (direct store): 512 elements = 8 KiB per inner iteration on 2 warps, the receive
# scatter's tuned shape
_CAPPED_BLOCK = 512
_CAPPED_NUM_WARPS = 2


def copy_fragments_capped(
    dst_addrs: np.ndarray,
    src_addrs: np.ndarray,
    sizes: np.ndarray,
    stream,
    *,
    num_programs: int,
) -> None:
    """Copy each fragment verbatim with a fixed grid of ``num_programs`` programs, asynchronously on
    the stream; the caller syncs. Unlike the batched copy there is no fallback: every fragment must
    be 16-byte sized, and a missing Triton or GPU raises, because the caller has another path."""
    if not _HAVE_TRITON or not torch.cuda.is_available():
        raise RuntimeError("the capped fragment copy needs Triton and a GPU")
    dst_addrs = np.asarray(dst_addrs, dtype=np.int64)
    src_addrs = np.asarray(src_addrs, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    n = int(src_addrs.size)
    if not (dst_addrs.size == n == sizes.size):
        raise ValueError(f"fragment arrays differ in length: {dst_addrs.size}, {n}, {sizes.size}")
    if n == 0:
        return
    nvec, _max_nvec, ok = _uniform_nelem(sizes)
    if not ok:
        raise ValueError("every fragment size must be a multiple of 16 bytes")
    dev = torch.device("cuda", torch.cuda.current_device())
    stream_handle = int(stream)
    with torch.cuda.stream(torch.cuda.ExternalStream(stream_handle)):
        pinned, devt = _get_meta_buffers(stream_handle, 3 * n, dev)
    host = pinned.numpy()
    host[:n] = dst_addrs
    host[n : 2 * n] = src_addrs
    host[2 * n : 3 * n] = nvec
    grid = (max(1, min(int(num_programs), n)),)
    # buffer reuse is safe: the caller syncs the stream between calls
    with torch.cuda.stream(torch.cuda.ExternalStream(stream_handle)):
        devt[: 3 * n].copy_(pinned[: 3 * n], non_blocking=True)
        _capped_copy_kernel[grid](
            devt[:n],
            devt[n : 2 * n],
            devt[2 * n : 3 * n],
            n,
            NUM_PROGRAMS=grid[0],
            BLOCK=_CAPPED_BLOCK,
            num_warps=_CAPPED_NUM_WARPS,
        )
