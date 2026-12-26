# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused PDL CuTe DSL routing + MXFP8 staging directly into a Kimi K3.1 MegaMoE bucket.

Collapses top-16 routing (896 experts), MXFP8 activation quantization, symmetric buffer copy, int64 ID
widening, FP32 weight storage, and trailing bucket padding (``topk_idx = -1``, ``topk_weights = 0``)
into one PDL-enabled kernel launch feeding ``K31Mxfp4MegaMoEKernel``.
"""

from __future__ import annotations

import functools
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from ....kernels.moe.route_ptx import _asm, _lv
from ....kernels.moe.route_tail import (
    _WIDE_BIAS_WORDS,
    NUM_EXPERTS,
    TOP_K,
    WEIGHTS_FP32,
    RouteWideKernel,
    _griddepcontrol_launch_dependents,
    _griddepcontrol_wait,
    _ld_nc_v4_f32,
    _mxfp8_quant_block,
    _rcp_approx_ftz,
    _st_global_b32,
    _sts_v4_f32,
)


@dsl_user_op
def _ld_global_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


_ROUTE_TOKENS = 8
_NUM_WARPS = 8
_QUANT_ROWS = 2
_QUANT_ROWS_WIDE = 8
_QUANT_WIDE_FROM = 513
_PAD_SLOTS_PER_CTA = 256


class MegaMoeMxfp8StageKernel(RouteWideKernel):
    """Fused top-16 FP32 routing + MXFP8 quantization + int64/fp32 tail padding into a MegaMoE bucket."""

    def __init__(
        self,
        cols: int,
        quant_rows: int = _QUANT_ROWS,
        use_pdl: bool = True,
        quant_mode: str = "mxfp8",
        padded_ep_size: int = 0,
    ):
        super().__init__(_ROUTE_TOKENS, _NUM_WARPS, use_pdl, WEIGHTS_FP32)
        if cols % 32:
            raise ValueError(f"cols={cols} must be a multiple of 32")
        if quant_mode not in ("mxfp8", "none"):
            raise ValueError(f"unknown quant_mode={quant_mode!r}")
        self.cols = cols
        self.blocks_per_row = cols // 32
        self.quant_rows = quant_rows
        self.quant_mode = quant_mode
        self.do_quant = quant_mode != "none"
        self.padded_ep_size = padded_ep_size
        if padded_ep_size:
            self.short_count, full_ranks = divmod(NUM_EXPERTS, padded_ep_size)
            self.first_short_expert = full_ranks * (self.short_count + 1)

    @cute.jit
    def __call__(
        self,
        m: Int32,
        capacity: Int32,
        logits_addr: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        x_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        real_rows_addr: Int64,
        stream: cuda.CUstream,
    ):
        scratch_words = self.topk_words

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scratch_words], 16]

        self.shared_storage = SharedStorage
        route_ctas = (m + (self.tokens - 1)) // self.tokens
        quant_ctas = (m + (self.quant_rows - 1)) // self.quant_rows if self.do_quant else Int32(0)
        pad_slots = (capacity - m) * TOP_K
        pad_ctas = (pad_slots + (_PAD_SLOTS_PER_CTA - 1)) // _PAD_SLOTS_PER_CTA
        total_ctas = route_ctas + quant_ctas + pad_ctas
        if total_ctas > 0:
            self.kernel(
                m,
                capacity,
                route_ctas,
                quant_ctas,
                logits_addr,
                bias_addr,
                ids_ptr,
                vals_addr,
                scale_bits,
                x_addr,
                xq_addr,
                xsf_addr,
                real_rows_addr,
            ).launch(
                grid=(total_ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        m: Int32,
        capacity: Int32,
        route_ctas: Int32,
        quant_ctas: Int32,
        logits_addr: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        x_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        real_rows_addr: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))
        live_m = m
        if real_rows_addr != Int64(0):
            rr = _ld_global_i32(real_rows_addr)
            if rr < live_m:
                live_m = rr
            if live_m < Int32(0):
                live_m = Int32(0)

        if cta < route_ctas:
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            scratch = storage.scratch.data_ptr().toint()
            bias_smem = scratch
            cand_all = bias_smem + _WIDE_BIAS_WORDS * 4
            top_all = cand_all + self.cand_words * 4
            team = warp
            cand_smem = cand_all + team * (self.region_slots * 16)
            top_smem = top_all + team * (TOP_K * 8)
            t_begin = cta * self.tokens
            t_end = t_begin + self.tokens
            if t_end > m:
                t_end = m
            for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
                v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
                _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            cute.arch.barrier()
            for token in cutlass.range(t_begin + team, t_end, self.teams, unroll=1):
                if token < live_m:
                    expert, weight_bits = self.select_token(
                        token,
                        lane,
                        logits_addr,
                        bias_smem,
                        scale_bits,
                        cand_smem,
                        top_smem,
                    )
                    if lane < TOP_K:
                        out = token * TOP_K + lane
                        if cutlass.const_expr(self.padded_ep_size != 0):
                            # Skip the final physical slot of each preceding short shard.
                            expert += (
                                cutlass.max(expert - self.first_short_expert, 0) // self.short_count
                            )
                        ids_t[out] = ids_t.element_type(expert)
                        _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                else:
                    if lane < TOP_K:
                        out = token * TOP_K + lane
                        ids_t[out] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
        elif cta < route_ctas + quant_ctas:
            if cutlass.const_expr(self.do_quant):
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > live_m:
                    r_end = live_m
                if r_begin < r_end:
                    n_blocks = (r_end - r_begin) * self.blocks_per_row
                    rcp448 = _rcp_approx_ftz(Float32(448.0))
                    for b in cutlass.range(tidx, n_blocks, self.threads, unroll=1):
                        row = r_begin + b // self.blocks_per_row
                        blk = b - (b // self.blocks_per_row) * self.blocks_per_row
                        elem = Int64(row) * Int64(self.cols) + Int64(blk * 32)
                        _mxfp8_quant_block(
                            x_addr + elem * Int64(2),
                            xq_addr + elem,
                            xsf_addr + Int64(row) * Int64(self.blocks_per_row) + Int64(blk),
                            rcp448,
                        )
        else:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            pad_cta = cta - route_ctas - quant_ctas
            slot = m * TOP_K + pad_cta * _PAD_SLOTS_PER_CTA + tidx
            if slot < capacity * TOP_K:
                ids_t[slot] = ids_t.element_type(-1)
                _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))

        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_launch_dependents()


MegaMoeMxfp8StageKernel.kernel.set_name_prefix(
    MegaMoeMxfp8StageKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled_stage(
    cols: int,
    quant_rows: int,
    use_pdl: bool,
    quant_mode: str,
    id_type=Int64,
    padded_ep_size: int = 0,
):
    kernel = MegaMoeMxfp8StageKernel(cols, quant_rows, use_pdl, quant_mode, padded_ep_size)
    dummy = Int64(1 << 20)
    ids_ptr = make_ptr(id_type, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    return cute.compile(
        kernel,
        Int32(64),
        Int32(64),
        dummy,
        dummy,
        ids_ptr,
        dummy,
        Int64(0),
        dummy,
        dummy,
        dummy,
        Int64(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        # O2 keeps the router candidates in registers when the dependency wait is absent.
        options="" if use_pdl else "--opt-level 2",
    )


def _stage_common(
    quant_mode: str,
    logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    bucket,
    *,
    real_rows: torch.Tensor | None = None,
    use_pdl: bool = True,
    padded_ep_size: int = 0,
) -> None:
    m, cols = x.shape
    capacity = bucket.max_tokens
    quant_rows = _QUANT_ROWS if m < _QUANT_WIDE_FROM else _QUANT_ROWS_WIDE
    id_type = Int32 if bucket.topk_idx.dtype == torch.int32 else Int64
    compiled = _compiled_stage(cols, quant_rows, use_pdl, quant_mode, id_type, padded_ep_size)
    scale_bits = struct.unpack("<q", struct.pack("<d", float(routed_scaling_factor)))[0]
    ids_ptr = make_ptr(
        id_type, int(bucket.topk_idx.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    rr_addr = int(real_rows.data_ptr()) if real_rows is not None else 0
    compiled(
        Int32(m),
        Int32(capacity),
        Int64(logits.data_ptr() if m > 0 else 1 << 20),
        Int64(bias.data_ptr()),
        ids_ptr,
        Int64(bucket.topk_weights.data_ptr()),
        Int64(scale_bits),
        Int64(x.data_ptr() if m > 0 else 1 << 20),
        Int64(bucket.activation.data_ptr()),
        Int64(bucket.activation_sf.data_ptr()),
        Int64(rr_addr),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )


def stage_route_and_mxfp8(
    logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    bucket,
    *,
    real_rows: torch.Tensor | None = None,
    use_pdl: bool = True,
    padded_ep_size: int = 0,
) -> None:
    """Route top-16 + quantize BF16 ``x`` to MXFP8 directly into ``bucket`` and pad tail slots."""
    _stage_common(
        "mxfp8",
        logits,
        bias,
        routed_scaling_factor,
        x,
        bucket,
        real_rows=real_rows,
        use_pdl=use_pdl,
        padded_ep_size=padded_ep_size,
    )


@cute.kernel
def _store_slots_kernel(
    src: cute.Pointer, dst: cute.Pointer, size: Int32, capacity: Int32, num_slots: Int32
):
    lane, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    i = block * 128 + lane
    if i < capacity:
        slot = Int32(-1)
        if i < size:
            value = cute.arch.load(src + i, Int32)
            if value != num_slots:
                slot = value
        cute.arch.store(dst + i, Int64(slot))


@cute.jit
def _store_slots(
    src: cute.Pointer,
    dst: cute.Pointer,
    size: Int32,
    capacity: Int32,
    num_slots: Int32,
    stream: cuda.CUstream,
):
    _store_slots_kernel(src, dst, size, capacity, num_slots).launch(
        grid=(cute.ceil_div(capacity, 128), 1, 1), block=(128, 1, 1), stream=stream
    )


@functools.cache
def _compiled_store_slots(device):
    return cute.compile(
        _store_slots,
        make_ptr(Int32, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int64, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        Int32(1),
        Int32(1),
        Int32(1),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def store_routed_slots(slots: torch.Tensor, dst: torch.Tensor, num_slots: int) -> None:
    """Write native int32 slots as int64, including -1 for every padded dispatch entry."""
    _compiled_store_slots(dst.device)(
        make_ptr(Int32, slots.data_ptr() or 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int64, dst.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(slots.numel()),
        Int32(dst.numel()),
        Int32(num_slots),
        stream=cuda.CUstream(torch.cuda.current_stream(dst.device).cuda_stream),
    )
