# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derive the index/latent page lists and eight DSA slot mappings from the native device page table."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import from_dlpack


class K31DecodePageMetadataKernel:
    def __init__(
        self, scale, index_scale, slots, page_size, dim, scale_bytes, rank=0, participants=0
    ):
        self.rank = rank
        self.participants = participants
        self.scale = scale
        self.index_scale = index_scale
        self.slots = slots
        self.page_size = page_size
        self.data_bytes = dim
        self.scale_bytes = scale_bytes

    @cute.jit
    def __call__(
        self,
        src,
        bounds,
        idx,
        pages,
        seq,
        kv,
        req,
        fp,
        scale,
        ptr,
        cached,
        ks,
        local_pages,
        ctx,
        rowlens,
        outlen,
        sched,
        stream: cuda.CUstream,
    ):
        self.kernel(
            src,
            bounds,
            idx,
            pages,
            seq,
            kv,
            req,
            fp,
            scale,
            ptr,
            cached,
            ks,
            local_pages,
            ctx,
            rowlens,
            outlen,
            sched,
        ).launch(
            grid=(cute.ceil_div(src.shape[0], 512), 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def physical(self, encoded):
        return cutlass.max(
            Int32(0), cutlass.min(Int32(self.slots - 1), Int32(encoded) // Int32(self.scale))
        )

    @cute.jit
    def local_count(self, n):
        length = cutlass.max(Int32(0), Int32(n))
        blocks = length >> 6
        whole = cutlass.max(Int32(0), (blocks - self.rank + 15) // 16)
        return whole * 64 + cutlass.select_((blocks & 15) == self.rank, length & 63, 0)

    @cute.kernel
    def kernel(
        self,
        src,
        bounds,
        idx,
        pages,
        seq,
        kv,
        req,
        fp,
        scale,
        ptr,
        cached,
        ks,
        local_pages,
        ctx,
        rowlens,
        outlen,
        sched,
    ):
        bid, _, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        ni = Int32(bounds[0])
        np = Int32(bounds[1])
        if cutlass.const_expr(self.participants > 0):
            length = Int32(ks[0])
            local = self.local_count(length)
            nblock = (local + 63) >> 6
            for j in cutlass.range_constexpr(4):
                c = bid * 512 + j * 128 + t
                if c < ((nblock + 3) // 4) * 4:
                    value = Int32(0)
                    if c < nblock:
                        column = c * 16 + self.rank
                        if column < ni:
                            value = self.physical(src[column]) * self.index_scale
                        else:
                            value = Int32(idx[0, column])
                    local_pages[0, c] = cutlass.max(value, Int32(0))
            if bid == 0:
                if t == 0:
                    ctx[0] = local
                    outlen[0] = length
                if t < 8:
                    rowlens[t] = self.local_count(length - 7 + t)
                tiles = (local + 255) >> 8
                quota = tiles // self.participants
                extra = tiles - quota * self.participants
                for lane_id in cutlass.range(t, self.participants + 1, 128):
                    at = lane_id * quota + cutlass.min(lane_id, extra)
                    sched[lane_id, 0] = cutlass.select_(at < tiles, Int32(0), Int32(1))
                    sched[lane_id, 1] = cutlass.select_(at < tiles, at, Int32(0))
        for k in cutlass.range_constexpr(4):
            c = bid * 512 + k * 128 + t
            if c < cutlass.max(ni, np):
                slot = self.physical(src[c])
                if c < ni:
                    idx[0, c] = slot * self.index_scale
                if c < np:
                    pages[0, c] = slot
        if bid == 0:
            nk = Int64(kv[0])
            nq = Int64(seq[0])
            before = nk - nq
            if t == 0:
                ptr[0] = Int64(0)
                ptr[1] = nk
                cached[0] = Int64(0)
                cached[1] = before
            if (t < 8) & (Int64(t) < nq):
                pos = before + Int64(t)
                col = cutlass.max(Int32(0), cutlass.min(Int32(idx.shape[1] - 1), Int32(pos >> 6)))
                page = Int32(0)
                if col < ni:
                    page = self.physical(src[col]) * self.index_scale
                else:
                    page = Int32(idx[0, col])
                inside = pos & Int64(63)
                offset = Int64(page) * (self.page_size * (self.data_bytes + self.scale_bytes))
                req[t] = Int32(0)
                fp[t] = offset + inside * self.data_bytes
                scale[t] = offset + self.page_size * self.data_bytes + inside * self.scale_bytes


K31DecodePageMetadataKernel.kernel.set_name_prefix(
    K31DecodePageMetadataKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
_compiled = {}


def form_pages(
    source,
    bounds,
    index,
    pages,
    seq,
    kv,
    req,
    fp,
    scale,
    kvptr,
    cached,
    *,
    encoded_scale,
    index_scale,
    slots,
    page_size,
    dim,
    quant,
    shard=None,
    index_lens=None,
):
    tensors = (source, bounds, index, pages, seq, kv, req, fp, scale, kvptr, cached)
    config = (encoded_scale, index_scale, slots, page_size, dim, 4 * (dim // quant))
    if shard is not None:
        assert shard.world == 16 and index_lens is not None
        config = (*config, shard.rank, shard.num_sms)
        extra = (
            index_lens.reshape(-1),
            shard.block_table,
            shard.ctx_lens,
            shard.row_lens,
            shard.kv_lens,
            shard.sched,
        )
    else:
        config = (*config, 0, 0)
        extra = (None,) * 6
    tensors = (*tensors, *extra)
    key = (
        source.device,
        config,
        tuple((v.shape, v.stride(), v.dtype) if v is not None else None for v in tensors),
    )
    views = [
        from_dlpack(v.detach(), assumed_align=v.element_size()) if v is not None else None
        for v in tensors
    ]
    st = cuda.CUstream(torch.cuda.current_stream(source.device).cuda_stream)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(K31DecodePageMetadataKernel(*config), *views, st)
        _compiled[key] = fn
    fn(*views, st)
