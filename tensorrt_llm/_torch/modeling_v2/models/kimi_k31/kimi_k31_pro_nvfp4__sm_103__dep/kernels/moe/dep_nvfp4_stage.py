# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused PDL CuTe DSL routing + NVFP4 group-16 staging directly into a Kimi K3.1 MegaMoE bucket.

Collapses DeepSeek-V3 one-group top-16 routing (896 experts), BF16->NVFP4 group-16 quantization
(unit global scale, E2M1 packed bytes + E4M3FN linear block scales), symmetric buffer writes,
int64 ID widening, FP32 weight storage, and trailing bucket padding (``topk_idx = -1``,
``topk_weights = 0``) into one PDL-enabled launch feeding ``K31Nvfp4MegaMoEKernel``.
"""

from __future__ import annotations

import functools
import struct
from typing import Any

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

_NUM_EXPERTS = 896
_TOP_K = 16
_LATENT_HIDDEN = 3584
_SF_VEC_SIZE = 16
_ROUTE_TOKENS = 8
_NUM_WARPS = 8
_QUANT_ROWS = 2
_QUANT_ROWS_WIDE = 8
_QUANT_WIDE_FROM = 513
_PAD_SLOTS_PER_CTA = 256
_ROUTE_ONLY = 1
_QUANT_ONLY = 2


def _nvfp4_block_ptx() -> str:
    """PTX for one 16-BF16 block -> 8 packed E2M1 bytes + 1 E4M3FN scale byte (input_scale=1.0)."""
    lines = [
        ".reg .u32 w<8>, r, eb, exp, man, sb, o<2>;",
        ".reg .b16 e;",
        ".reg .b8 q<8>;",
        ".reg .f32 f<16>, amax, t, sf, sub_f, sf_f32, sc;",
        ".reg .pred pnz, pe0;",
        "ld.global.v4.b32 {w0, w1, w2, w3}, [$0];",
        "ld.global.v4.b32 {w4, w5, w6, w7}, [$0+16];",
    ]
    for i in range(8):
        lines += [
            f"shl.b32 r, w{i}, 16;",
            f"mov.b32 f{2 * i}, r;",
            f"and.b32 r, w{i}, 0xFFFF0000;",
            f"mov.b32 f{2 * i + 1}, r;",
        ]
    lines.append("abs.f32 amax, f0;")
    for i in range(1, 16):
        lines += [f"abs.f32 t, f{i};", "max.f32 amax, amax, t;"]
    lines += [
        "mul.rn.f32 sf, amax, $3;",
        "cvt.rn.satfinite.e4m3x2.f32 e, sf, sf;",
        "cvt.u32.u16 eb, e;",
        "and.b32 eb, eb, 255;",
        "st.global.u8 [$2], eb;",
        # Decode non-negative finite E4M3FN byte eb -> FP32 sf_f32:
        # normal (exp > 0): ((exp + 120) << 23) | (man << 20);
        # subnormal/zero (exp == 0): float(man) * 2^-9 (0x3B000000).
        "shr.b32 exp, eb, 3;",
        "and.b32 exp, exp, 15;",
        "and.b32 man, eb, 7;",
        "add.u32 sb, exp, 120;",
        "shl.b32 sb, sb, 23;",
        "shl.b32 r, man, 20;",
        "or.b32 sb, sb, r;",
        "cvt.rn.f32.u32 sub_f, man;",
        "mul.rn.f32 sub_f, sub_f, 0f3B000000;",
        "mov.b32 sf_f32, sb;",
        "setp.eq.u32 pe0, exp, 0;",
        "selp.f32 sf_f32, sub_f, sf_f32, pe0;",
        "rcp.approx.ftz.f32 sc, sf_f32;",
        "setp.ne.f32 pnz, amax, 0f00000000;",
        "selp.f32 sc, sc, 0f00000000, pnz;",
    ]
    for i in range(16):
        lines.append(f"mul.rn.f32 f{i}, f{i}, sc;")
    for k in range(8):
        lines.append(f"cvt.rn.satfinite.e2m1x2.f32 q{k}, f{2 * k + 1}, f{2 * k};")
    lines += [
        "mov.b32 o0, {q0, q1, q2, q3};",
        "mov.b32 o1, {q4, q5, q6, q7};",
        "st.global.v2.b32 [$1], {o0, o1};",
    ]
    return "{\n" + "\n".join(lines) + "\n}"


_NVFP4_BLOCK_PTX = _nvfp4_block_ptx()


if IS_CUTLASS_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    from ....kernels.moe.route_ptx import _asm, _fv, _lv
    from ....kernels.moe.route_tail import (
        _WIDE_BIAS_WORDS,
        NUM_EXPERTS,
        TOP_K,
        WEIGHTS_FP32,
        RouteWideKernel,
        _griddepcontrol_launch_dependents,
        _griddepcontrol_wait,
        _ld_nc_v4_f32,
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

    @dsl_user_op
    def _nvfp4_quant_block(src, dst, sf_dst, rcp6, *, loc=None, ip=None):
        """NVFP4 (E2M1 x E4M3FN per 16, scale=1.0) quantization of 16 BF16 values."""
        _asm(
            None,
            [
                _lv(src, loc=loc, ip=ip),
                _lv(dst, loc=loc, ip=ip),
                _lv(sf_dst, loc=loc, ip=ip),
                _fv(rcp6, loc=loc, ip=ip),
            ],
            _NVFP4_BLOCK_PTX,
            "l,l,l,f",
            loc=loc,
            ip=ip,
        )

    class MegaMoeNvfp4StageKernel(RouteWideKernel):
        """Fused top-16 FP32 routing + NVFP4 group-16 quantization + int64/fp32 tail padding."""

        def __init__(
            self,
            cols: int,
            quant_rows: int = _QUANT_ROWS,
            use_pdl: bool = True,
            padded_ep_size: int = 0,
            part: int = 0,
        ) -> None:
            super().__init__(_ROUTE_TOKENS, _NUM_WARPS, use_pdl, WEIGHTS_FP32)
            if cols % _SF_VEC_SIZE:
                raise ValueError(f"cols={cols} must be a multiple of {_SF_VEC_SIZE}")
            self.part = part
            self.cols = cols
            self.blocks_per_row = cols // _SF_VEC_SIZE
            self.quant_rows = quant_rows
            self.padded_ep_size = padded_ep_size
            if padded_ep_size:
                self.short_count, full_ranks = divmod(_NUM_EXPERTS, padded_ep_size)
                self.first_short_expert = full_ranks * (self.short_count + 1)

        @cute.jit
        def __call__(
            self,
            m: Int32,
            capacity: Int32,
            sf_stride: Int32,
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
        ) -> None:
            scratch_words = self.topk_words

            @cute.struct
            class SharedStorage:
                scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scratch_words], 16]

            self.shared_storage = SharedStorage
            route_ctas = (m + (self.tokens - 1)) // self.tokens
            quant_ctas = (m + (self.quant_rows - 1)) // self.quant_rows
            pad_slots = (capacity - m) * TOP_K
            pad_ctas = (pad_slots + (_PAD_SLOTS_PER_CTA - 1)) // _PAD_SLOTS_PER_CTA
            if cutlass.const_expr(self.part == _ROUTE_ONLY):
                quant_ctas = Int32(0)
            if cutlass.const_expr(self.part == _QUANT_ONLY):
                route_ctas = Int32(0)
                pad_ctas = Int32(0)
            total_ctas = route_ctas + quant_ctas + pad_ctas
            if total_ctas > 0:
                self.kernel(
                    m,
                    capacity,
                    sf_stride,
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
            sf_stride: Int32,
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
        ) -> None:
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
                                # Each preceding short rank leaves its last slot unused.
                                expert += (
                                    cutlass.max(expert - self.first_short_expert, 0)
                                    // self.short_count
                                )
                            ids_t[out] = ids_t.element_type(expert)
                            _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                    else:
                        if lane < TOP_K:
                            out = token * TOP_K + lane
                            ids_t[out] = ids_t.element_type(-1)
                            _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
            elif cta < route_ctas + quant_ctas:
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > live_m:
                    r_end = live_m
                if r_begin < r_end:
                    n_blocks = (r_end - r_begin) * self.blocks_per_row
                    rcp6 = _rcp_approx_ftz(Float32(6.0))
                    for b in cutlass.range(tidx, n_blocks, self.threads, unroll=1):
                        row = r_begin + b // self.blocks_per_row
                        blk = b - (b // self.blocks_per_row) * self.blocks_per_row
                        elem = Int64(row) * Int64(self.cols) + Int64(blk * _SF_VEC_SIZE)
                        _nvfp4_quant_block(
                            x_addr + elem * Int64(2),
                            xq_addr + (elem >> Int64(1)),
                            xsf_addr + Int64(row) * Int64(sf_stride) + Int64(blk),
                            rcp6,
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

    MegaMoeNvfp4StageKernel.kernel.set_name_prefix(
        MegaMoeNvfp4StageKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_stage(
        cols: int,
        quant_rows: int,
        use_pdl: bool,
        id_type=Int64,
        padded_ep_size: int = 0,
        part: int = 0,
    ):
        kernel = MegaMoeNvfp4StageKernel(cols, quant_rows, use_pdl, padded_ep_size, part)
        dummy = Int64(1 << 20)
        ids_ptr = make_ptr(id_type, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
        return cute.compile(
            kernel,
            Int32(64),
            Int32(64),
            Int32(cols // _SF_VEC_SIZE),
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


def _route_fallback(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        router_logits.is_cuda
        and hasattr(torch.ops, "trtllm")
        and hasattr(torch.ops.trtllm, "noaux_tc_op")
    ):
        weights, ids = torch.ops.trtllm.noaux_tc_op(
            router_logits.float().contiguous(),
            bias.float().contiguous(),
            1,
            1,
            top_k,
            float(routed_scaling_factor),
        )
        return weights.to(torch.float32), ids.to(torch.int64)
    scores = 0.5 * torch.tanh(0.5 * router_logits.float()) + 0.5
    choice = scores + bias.float()
    ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :top_k]
    sel = torch.gather(scores, 1, ids).double()
    total = sel.sum(dim=-1, keepdim=True) + 1e-20
    weights = (sel * float(routed_scaling_factor) / total).to(torch.float32)
    return weights, ids.to(torch.int64)


def _stage_fallback(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    bucket: Any,
    *,
    real_rows: torch.Tensor | None = None,
    padded_ep_size: int = 0,
) -> None:
    m, cols = x.shape
    capacity = bucket.max_tokens
    top_k = int(bucket.topk_idx.shape[-1])
    if m > 0:
        weights, ids = _route_fallback(router_logits[:m], bias, routed_scaling_factor, top_k)
        if padded_ep_size:
            per_rank, full_ranks = divmod(_NUM_EXPERTS, padded_ep_size)
            ids = ids + (ids - full_ranks * (per_rank + 1)).clamp_min(0) // per_rank
        scale_one = torch.ones(1, dtype=torch.float32, device=x.device)
        packed, sf = torch.ops.trtllm.fp4_quantize(
            x[:m].contiguous(), scale_one, _SF_VEC_SIZE, False, False
        )
        packed = packed.view(torch.uint8)
        sf_blocks = cols // _SF_VEC_SIZE
        sf = sf.view(torch.uint8).view(m, sf_blocks)
        if real_rows is not None:
            # A fixed shape keeps the live count on device under torch.compile.
            live = torch.arange(m, device=x.device)[:, None] < real_rows.reshape(())
            ids = torch.where(live, ids, -1)
            weights = torch.where(live, weights, 0.0)
            packed = torch.where(live, packed, bucket.activation[:m])
            sf = torch.where(live, sf, bucket.activation_sf[:m, :sf_blocks])
        bucket.topk_idx[:m].copy_(ids)
        bucket.topk_weights[:m].copy_(weights)
        bucket.activation[:m].copy_(packed)
        bucket.activation_sf[:m, :sf_blocks].copy_(sf)
    if m < capacity:
        bucket.topk_idx[m:].fill_(-1)
        bucket.topk_weights[m:].zero_()


def stage_route_and_nvfp4(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    bucket: Any,
    *,
    real_rows: torch.Tensor | None = None,
    use_pdl: bool = True,
    padded_ep_size: int = 0,
) -> None:
    """Route top-16 + quantize BF16 ``x`` to NVFP4 (group-16, scale=1.0) directly into ``bucket``."""
    m, cols = x.shape
    use_cute = (
        IS_CUTLASS_DSL_AVAILABLE
        and cols == _LATENT_HIDDEN
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and (m == 0 or x.data_ptr() % 16 == 0)
        and router_logits.shape[-1] == _NUM_EXPERTS
        and bucket.topk_idx.shape[-1] == _TOP_K
        and not torch.compiler.is_compiling()
    )
    if not use_cute:
        _stage_fallback(
            router_logits,
            bias,
            routed_scaling_factor,
            x,
            bucket,
            real_rows=real_rows,
            padded_ep_size=padded_ep_size,
        )
        return

    _launch_stage(
        router_logits, x, bias, routed_scaling_factor, bucket, real_rows, padded_ep_size, use_pdl, 0
    )


def stage_dep24_part(
    operand: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    bucket: Any,
    real_rows: torch.Tensor | None,
    padded_ep_size: int,
    *,
    route: bool,
) -> None:
    """Write this producer's rows into its disjoint region of the selected bucket."""
    _launch_stage(
        operand if route else None,
        None if route else operand,
        bias,
        routed_scaling_factor,
        bucket,
        real_rows,
        padded_ep_size,
        True,
        _ROUTE_ONLY if route else _QUANT_ONLY,
    )


def _launch_stage(
    router_logits: torch.Tensor | None,
    x: torch.Tensor | None,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    bucket: Any,
    real_rows: torch.Tensor | None,
    padded_ep_size: int,
    use_pdl: bool,
    part: int,
) -> None:
    primary = x if x is not None else router_logits
    assert primary is not None
    m = primary.shape[0]
    cols = _LATENT_HIDDEN
    capacity = bucket.max_tokens
    sf_stride = int(bucket.activation_sf.stride(0))
    quant_rows = _QUANT_ROWS if m < _QUANT_WIDE_FROM else _QUANT_ROWS_WIDE
    id_type = Int32 if bucket.topk_idx.dtype == torch.int32 else Int64
    compiled = _compiled_stage(cols, quant_rows, use_pdl, id_type, padded_ep_size, part)
    scale_bits = struct.unpack("<q", struct.pack("<d", float(routed_scaling_factor)))[0]
    ids_ptr = make_ptr(
        id_type, int(bucket.topk_idx.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    rr_addr = int(real_rows.data_ptr()) if real_rows is not None else 0
    compiled(
        Int32(m),
        Int32(capacity),
        Int32(sf_stride),
        Int64(router_logits.data_ptr() if router_logits is not None and m > 0 else 1 << 20),
        Int64(bias.data_ptr()),
        ids_ptr,
        Int64(bucket.topk_weights.data_ptr()),
        Int64(scale_bits),
        Int64(x.data_ptr() if x is not None and m > 0 else 1 << 20),
        Int64(bucket.activation.data_ptr()),
        Int64(bucket.activation_sf.data_ptr()),
        Int64(rr_addr),
        cuda.CUstream(torch.cuda.current_stream(primary.device).cuda_stream),
    )


def _register_prewarm_completion() -> None:
    """Register `_compiled_stage` row-class completion with target-local `ops/common/jit_prewarm`."""
    import sys

    from ...ops.common import jit_prewarm

    jit_prewarm.register_completion(
        sys.modules[__name__],
        "_compiled_stage",
        lambda a: [("_compiled_stage", (a[0], r, *a[2:])) for r in (_QUANT_ROWS, _QUANT_ROWS_WIDE)],
    )


_register_prewarm_completion()
