# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 projections of one input in one launch at decode row counts.

The projections share the input and its static per-tensor scale; each keeps its own weight scale.
Main's warp-MMA kernel runs over the concatenated weights with the BF16 rows quantized in
registers (``scaleMatrixPerTensorVec``'s arithmetic, so the E4M3 input is today's bit for bit).
Every projection spans whole CTAs, and each CTA reads its projection's weight scale; the output
columns before ``split_out`` and after it land in two tensors.
"""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from ..dense.ptx_math import ENABLE_PDL

#: The most rows of one launch here; larger steps keep one projection per launch.
MAX_ROWS = 32
#: Maximum rows for single-GEMM cuBLAS + fused segment rescale-split.
CUBLAS_RESCALE_MAX_ROWS = 256
_OP = "trtllm::shortcut_fp8_merged"
_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)


@triton.jit
def _seg_rescale_split_kernel(
    inp,
    out0,
    out1,
    input_scale,
    scales_col,
    SPLIT_OUT: tl.constexpr,
    N_TOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = col < N_TOT
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    v = tl.load(inp + row * N_TOT + col, mask=m, other=0.0).to(tl.float64)
    s_in = tl.load(input_scale).to(tl.float64)
    s_w = tl.load(scales_col + col, mask=m, other=1.0).to(tl.float64)
    y = ((v * s_in) * s_w).to(tl.bfloat16)
    m0 = col < SPLIT_OUT
    m1 = (col >= SPLIT_OUT) & m
    tl.store(out0 + row * SPLIT_OUT + col, y, mask=m0)
    tl.store(out1 + row * (N_TOT - SPLIT_OUT) + (col - SPLIT_OUT), y, mask=m1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


_UNIT_SCALE_F32: dict[int, torch.Tensor] = {}


def _unit_scale_f32(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    scale = _UNIT_SCALE_F32.get(idx)
    if scale is None:
        scale = torch.ones((1,), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _UNIT_SCALE_F32[idx] = scale
    return scale


def _validate_scales_and_weight(
    device: torch.device,
    k: int,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    split_out: int,
    *,
    weight_scales: torch.Tensor | None = None,
    segment_rows: Sequence[int] | None = None,
    ws0: torch.Tensor | None = None,
    scales_rel: torch.Tensor | None = None,
) -> None:
    if not (
        weight.is_cuda
        and weight.device == device
        and weight.ndim == 2
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight.shape[1] == k
    ):
        raise ValueError("weight must be a contiguous 2-D CUDA FP8 E4M3 tensor matching input K")
    n_tot = weight.shape[0]
    if not (0 < split_out < n_tot):
        raise ValueError(f"split_out={split_out} must lie inside (0, {n_tot})")
    if not (
        input_scale.is_cuda
        and input_scale.device == device
        and input_scale.dtype == torch.float32
        and input_scale.numel() == 1
    ):
        raise ValueError("input_scale must be a 1-element CUDA FP32 tensor on the input device")
    if segment_rows is not None:
        if not segment_rows or any(r <= 0 for r in segment_rows):
            raise ValueError("segment_rows must contain positive widths")
        if sum(segment_rows) != n_tot:
            raise ValueError("segment_rows must sum to weight.shape[0]")
    if weight_scales is not None:
        if not (
            weight_scales.is_cuda
            and weight_scales.device == device
            and weight_scales.dtype == torch.float32
            and weight_scales.is_contiguous()
            and (segment_rows is None or weight_scales.numel() == len(segment_rows))
        ):
            raise ValueError(
                "weight_scales must be a contiguous CUDA FP32 tensor matching segment_rows"
            )
    if ws0 is not None:
        if not (
            ws0.is_cuda and ws0.device == device and ws0.dtype == torch.float32 and ws0.numel() == 1
        ):
            raise ValueError("ws0 must be a 1-element CUDA FP32 tensor on the input device")
    if scales_rel is not None:
        if not (
            scales_rel.is_cuda
            and scales_rel.device == device
            and scales_rel.dtype == torch.float32
            and scales_rel.is_contiguous()
            and scales_rel.shape == (n_tot,)
        ):
            raise ValueError(
                "scales_rel must be a contiguous CUDA FP32 vector of length weight.shape[0]"
            )


def _cublas_rescale_split(
    packed: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    ws0: torch.Tensor,
    scales_rel: torch.Tensor,
    split_out: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (
        packed.is_cuda
        and packed.ndim == 2
        and packed.dtype == torch.float8_e4m3fn
        and packed.is_contiguous()
    ):
        raise ValueError("packed FP8 activations must be a contiguous 2-D CUDA FP8 E4M3 tensor")
    _validate_scales_and_weight(
        packed.device,
        packed.shape[1],
        weight,
        input_scale,
        split_out,
        ws0=ws0,
        scales_rel=scales_rel,
    )
    rows = packed.shape[0]
    n_tot = weight.shape[0]
    unit = _unit_scale_f32(packed.device)
    raw = torch.ops.trtllm.cublas_scaled_mm(
        packed,
        weight.t(),
        scale_a=unit,
        scale_b=unit,
        bias=None,
        out_dtype=torch.float32,
        output_buffer_kind=0,
        group=None,
    )
    out0 = torch.empty((rows, split_out), dtype=out_dtype, device=packed.device)
    out1 = torch.empty((rows, n_tot - split_out), dtype=out_dtype, device=packed.device)
    pdl = ENABLE_PDL
    _seg_rescale_split_kernel[(rows, triton.cdiv(n_tot, 256))](
        raw,
        out0,
        out1,
        input_scale.reshape(1),
        scales_rel,
        SPLIT_OUT=split_out,
        N_TOT=n_tot,
        BLOCK_N=256,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out0, out1


@functools.lru_cache(maxsize=None)
def _kernel_class():
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Float64, Int16, Int32, Uint8, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:
        from cutlass.utils import SmemAllocator as _SmemAllocator

    from tensorrt_llm._torch.kernels.blackwell.low_m_mma_gemm import (
        CHUNK,
        N_TILE,
        LowMMmaGemmKernel,
        _rcp_rn,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
    )

    @dsl_user_op
    def _mul_f64(a: Float32, b: Float32, *, loc=None, ip=None) -> Float64:
        """Compute exact ``float64(a) * float64(b)`` for two FP32 scales."""
        prod = llvm.inline_asm(
            T.f64(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t"
            ".reg .f64 da, db;\n\t"
            "cvt.f64.f32 da, $1;\n\t"
            "cvt.f64.f32 db, $2;\n\t"
            "mul.rn.f64 $0, da, db;\n\t"
            "}\n",
            "=d,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float64(prod)

    @dsl_user_op
    def _scale_f64_to_bf16_bits(dot: Float32, alpha64: Float64, *, loc=None, ip=None) -> Int16:
        """Compute ``float64(dot) * alpha64`` and round once to BF16 bits."""
        bits = llvm.inline_asm(
            T.i16(),
            [
                Float32(dot).ir_value(loc=loc, ip=ip),
                Float64(alpha64).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t"
            ".reg .f64 d, d_back;\n\t"
            ".reg .f32 f;\n\t"
            ".reg .b32 fb, f_odd;\n\t"
            ".reg .pred inexact;\n\t"
            "cvt.f64.f32 d, $1;\n\t"
            "mul.rn.f64 d, d, $2;\n\t"
            "cvt.rz.f32.f64 f, d;\n\t"
            "cvt.f64.f32 d_back, f;\n\t"
            "setp.ne.f64 inexact, d, d_back;\n\t"
            "mov.b32 fb, f;\n\t"
            "or.b32 f_odd, fb, 1;\n\t"
            "selp.b32 fb, f_odd, fb, inexact;\n\t"
            "mov.b32 f, fb;\n\t"
            "cvt.rn.bf16.f32 $0, f;\n\t"
            "}\n",
            "=h,f,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Int16(bits)

    class SegmentScaledLowMKernel(LowMMmaGemmKernel):
        """Warp-MMA kernel with one weight scale per run of CTAs."""

        def __init__(self, *, segment_starts: Sequence[int], **kwargs: Any):
            super().__init__(**kwargs)
            # First CTA index of every segment after the first.
            self.segment_starts = tuple(segment_starts)

        @cute.kernel
        def kernel(
            self,
            gA16: cute.Tensor,
            gA8: cute.Tensor,
            gB: cute.Tensor,
            gSw: cute.Tensor,
            gSin: cute.Tensor,
            gSo: cute.Tensor,
            gB2: cute.Tensor,
            gC: cute.Tensor,
            gC2: cute.Tensor,
            gCw: cute.Tensor,
            gCs: cute.Tensor,
            gSlot: cute.Tensor,
            gWin: cute.Tensor,
            copy_a16: cute.CopyAtom,
            copy_a8: cute.CopyAtom,
            copy_b: cute.CopyAtom,
            copy_b2: cute.CopyAtom,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            smem = _SmemAllocator()
            red = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (self.k_warps, self.row_tiles * 16, self.max_cols),
                    stride=(self.row_tiles * 16 * self.max_cols, self.max_cols, 1),
                ),
                byte_alignment=16,
            )
            part = red
            group = bidx
            kslice = 0
            if cutlass.const_expr(self.ksplit > 1):
                part = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (self.row_tiles * 16, self.max_cols), stride=(self.max_cols, 1)
                    ),
                    byte_alignment=16,
                )
                group = bidx // self.ksplit
                kslice = bidx % self.ksplit
            self._cta(
                gA16,
                gA8,
                gB,
                gSw,
                gSin,
                gSo,
                gB2,
                gC,
                gC2,
                gCw,
                gCs,
                gSlot,
                gWin,
                red,
                part,
                red,
                copy_a16,
                copy_a8,
                copy_b,
                copy_b2,
                tidx,
                group,
                kslice,
                True,
            )

        @cute.jit
        def _cta(
            self,
            gA16: cute.Tensor,
            gA8: cute.Tensor,
            gB: cute.Tensor,
            gSw: cute.Tensor,
            gSin: cute.Tensor,
            gSo: cute.Tensor,
            gB2: cute.Tensor,
            gC: cute.Tensor,
            gC2: cute.Tensor,
            gCw: cute.Tensor,
            gCs: cute.Tensor,
            gSlot: cute.Tensor,
            gWin: cute.Tensor,
            red: cute.Tensor,
            part: cute.Tensor,
            xs: cute.Tensor,
            copy_a16: cute.CopyAtom,
            copy_a8: cute.CopyAtom,
            copy_b: cute.CopyAtom,
            copy_b2: cute.CopyAtom,
            tidx,
            cta,
            kslice,
            fp8: cutlass.Constexpr,
        ) -> None:
            warp = tidx // 32
            lane = tidx % 32
            r = lane // 4
            q = lane % 4

            num_rows: cutlass.Constexpr = self.num_rows
            row_tiles: cutlass.Constexpr = self.row_tiles
            k_warps: cutlass.Constexpr = self.k_warps
            chunks: cutlass.Constexpr = self.chunks_per_warp
            n_tiles: cutlass.Constexpr = self.n_tiles
            cols: cutlass.Constexpr = N_TILE * n_tiles

            n0 = cta * cols
            k_warp0 = (kslice * k_warps + warp) * (chunks * CHUNK)

            segment = Int32(0)
            for i in cutlass.range_constexpr(len(self.segment_starts)):
                if cta >= self.segment_starts[i]:
                    segment = segment + 1

            w8 = cute.make_rmem_tensor(
                cute.make_layout((n_tiles * chunks, 16), stride=(16, 1)), Uint8
            )
            gB_vec = cute.logical_divide(gB, (None, 16))
            for nt in cutlass.range_constexpr(n_tiles):
                b_row = n0 + N_TILE * nt + r
                for c in cutlass.range_constexpr(chunks):
                    k0 = k_warp0 + c * CHUNK + 16 * q
                    cute.copy(copy_b, gB_vec[b_row, (None, k0 // 16)], w8[nt * chunks + c, None])
            s_w = gSw[segment]
            s_in = gSin[0]
            alpha64 = _mul_f64(s_in, s_w)
            factor = _rcp_rn(s_in)

            if const_expr(self.use_pdl and self.early_trigger):
                griddepcontrol_launch_dependents()
            if const_expr(self.use_pdl):
                griddepcontrol_wait()
            if const_expr(self.use_pdl and self.release_after_wait):
                griddepcontrol_launch_dependents()

            acc = cute.make_rmem_tensor(
                cute.make_layout((n_tiles * row_tiles, 4), stride=(4, 1)), Float32
            )
            acc.fill(0.0)
            swap: cutlass.Constexpr = self.swap_ab and n_tiles % 2 == 0
            if const_expr(swap):
                self._mainloop_fp8_swap(
                    acc, gA16, gA8, w8, factor, copy_a16, copy_a8, k_warp0, r, q, n_tiles
                )
            else:
                self._mainloop_fp8(
                    acc, gA16, gA8, w8, factor, copy_a16, copy_a8, k_warp0, r, q, n_tiles
                )

            if const_expr(swap):
                for pair in cutlass.range_constexpr(n_tiles // 2):
                    col = 2 * N_TILE * pair + r
                    red[warp, 2 * q, col] = acc[pair, 0]
                    red[warp, 2 * q + 1, col] = acc[pair, 1]
                    red[warp, 2 * q, col + N_TILE] = acc[pair, 2]
                    red[warp, 2 * q + 1, col + N_TILE] = acc[pair, 3]
            else:
                for nt in cutlass.range_constexpr(n_tiles):
                    for t in cutlass.range_constexpr(row_tiles):
                        col = N_TILE * nt + 2 * q
                        red[warp, 16 * t + r, col] = acc[nt * row_tiles + t, 0]
                        red[warp, 16 * t + r, col + 1] = acc[nt * row_tiles + t, 1]
                        red[warp, 16 * t + r + 8, col] = acc[nt * row_tiles + t, 2]
                        red[warp, 16 * t + r + 8, col + 1] = acc[nt * row_tiles + t, 3]
            cute.arch.sync_threads()

            if const_expr(self.ksplit == 1):
                for idx in cutlass.range(tidx, num_rows * cols, 32 * k_warps):
                    row = idx // cols
                    col = idx % cols
                    dot = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        dot = dot + red[w, row, col]
                    out_col = n0 + col
                    bf16 = _scale_f64_to_bf16_bits(dot, alpha64).bitcast(BFloat16)
                    if out_col < self.split_out:
                        gC[row, out_col] = bf16
                    else:
                        gC2[row, out_col - self.split_out] = bf16
            else:
                for idx in cutlass.range(tidx, num_rows * cols, 32 * k_warps):
                    row = idx // cols
                    col = idx % cols
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        total = total + red[w, row, col]
                    part[row, col] = total
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                for idx in cutlass.range(
                    kslice + tidx * self.ksplit, num_rows * cols, 32 * k_warps * self.ksplit
                ):
                    row = idx // cols
                    col = idx % cols
                    dot = self._cluster_sum(part, row, col)
                    out_col = n0 + col
                    bf16 = _scale_f64_to_bf16_bits(dot, alpha64).bitcast(BFloat16)
                    if out_col < self.split_out:
                        gC[row, out_col] = bf16
                    else:
                        gC2[row, out_col - self.split_out] = bf16
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

            if const_expr(self.use_pdl and not self.early_trigger and not self.release_after_wait):
                griddepcontrol_launch_dependents()

    SegmentScaledLowMKernel.kernel.set_name_prefix(
        SegmentScaledLowMKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    return SegmentScaledLowMKernel


_COMPILED = {}


def _compiled(rows, k, n, split_out, segment_rows, tactic, use_pdl, device):
    key = (rows, k, n, split_out, segment_rows, tactic, use_pdl, device.index)
    if key not in _COMPILED:
        if torch.cuda.is_current_stream_capturing():
            return None
        _COMPILED[key] = _compile(rows, k, n, split_out, segment_rows, tactic, use_pdl, device)
    return _COMPILED[key]


def _compile(rows, k, n, split_out, segment_rows, tactic, use_pdl, device):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    k_warps, n_tiles, ksplit, swap, min_blocks = tactic
    cols = 8 * n_tiles
    starts, total = [], 0
    for width in segment_rows[:-1]:
        total += width
        starts.append(total // cols)
    kernel = _kernel_class()(
        segment_starts=starts,
        num_rows=rows,
        k_extent=k,
        k_warps=k_warps,
        use_pdl=use_pdl,
        n_fp8=n,
        n_tiles=n_tiles,
        fp8_act="quant",
        split_out=split_out,
        early_trigger=True,
        ksplit=ksplit,
        swap_ab=bool(swap) and rows <= 8,
        min_blocks=min_blocks,
    )
    a16 = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    w = torch.empty((n, k), dtype=torch.uint8, device=device)
    scales = torch.ones((len(segment_rows),), dtype=torch.float32, device=device)
    ones = warp_mma._dummy("s", device)
    out = torch.empty((rows, split_out), dtype=torch.bfloat16, device=device)
    out2 = torch.empty((rows, n - split_out), dtype=torch.bfloat16, device=device)
    dummies = [warp_mma._dummy(kind, device) for kind in ("a8", "b16", "cw", "cs", "slot", "win")]
    a8, b16, cw, cs, slot, win = dummies
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    return cute.compile(
        kernel,
        *(graph_safe_cute_tensor(t) for t in (a16, a8, w, scales, ones, ones, b16, out, out2)),
        *(graph_safe_cute_tensor(t) for t in (cw, cs, slot, win)),
        stream,
    )


def fits(tactic: tuple[int, ...], segment_rows: Sequence[int]) -> bool:
    """Return True when every projection spans whole CTAs of ``tactic``."""
    return (
        len(tactic) == 5
        and tactic[1] > 0
        and all(width % (8 * tactic[1]) == 0 for width in segment_rows)
    )


def merged_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_scale: torch.Tensor,
    split_out: int,
    segment_rows: Sequence[int],
    tactic: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute ``x @ weight.T`` with per-segment weight scales, split at ``split_out``.

    Returns ``None`` during CUDA graph capture if the required kernel is not yet compiled.
    """
    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    if x.ndim != 2:
        raise ValueError(f"unsupported merged FP8 input shape={tuple(x.shape)} dtype={x.dtype}")
    rows, k = x.shape
    n = weight.shape[0]
    seg = tuple(segment_rows)
    _validate_scales_and_weight(
        x.device,
        k,
        weight,
        input_scale,
        split_out,
        weight_scales=weight_scales,
        segment_rows=seg,
    )
    if rows == 0:
        return (
            torch.empty((0, split_out), dtype=torch.bfloat16, device=x.device),
            torch.empty((0, n - split_out), dtype=torch.bfloat16, device=x.device),
        )
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and 1 <= rows <= MAX_ROWS
    ):
        raise ValueError(f"unsupported merged FP8 input shape={tuple(x.shape)} dtype={x.dtype}")
    if not fits(tactic, seg):
        raise ValueError(f"tactic={tactic} does not fit segment_rows={seg}")
    fn = _compiled(rows, k, n, split_out, seg, tuple(tactic), ENABLE_PDL, x.device)
    if fn is None:
        return None
    out = torch.empty((rows, split_out), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((rows, n - split_out), dtype=torch.bfloat16, device=x.device)
    dev = x.device
    dummies = [warp_mma._dummy(kind, dev) for kind in ("a8", "b16", "cw", "cs", "slot", "win")]
    a8, b16, cw, cs, slot, win = dummies
    ones = warp_mma._dummy("s", dev)
    fn(
        *(
            graph_safe_cute_tensor(t)
            for t in (
                x,
                a8,
                weight.view(torch.uint8),
                weight_scales,
                input_scale.reshape(1),
                ones,
                b16,
                out,
                out2,
            )
        ),
        *(graph_safe_cute_tensor(t) for t in (cw, cs, slot, win)),
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    return out, out2


def _bucket(rows: int) -> int:
    return rows if rows <= 8 else next((b for b in _BUCKETS if b >= rows), -1)


@functools.lru_cache(maxsize=None)
def _tuning():
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    class MergedRunner(TunableRunner):
        def __init__(self, split_out, segment_rows):
            self.split_out = split_out
            self.segment_rows = tuple(segment_rows)

        def unique_id(self):
            return ("shortcut_fp8_merged", self.split_out, self.segment_rows)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            rows, k = x.shape
            return [
                t
                for t in warp_mma.candidate_tactics(rows, weight.shape[0], k, True)
                if fits(warp_mma._tactic3(t), self.segment_rows)
            ]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scales, input_scale, _ws0, _scales_rel = inputs
            rows, k = x.shape
            if tactic == -1:
                tactic = default_tactic(rows, weight.shape[0], k, self.segment_rows)
                if tactic is None:
                    return None
            return merged_fp8(
                x,
                weight,
                weight_scales,
                input_scale,
                self.split_out,
                self.segment_rows,
                warp_mma._tactic3(tactic),
            )

    class CublasSplitRunner(TunableRunner):
        def __init__(self, split_out, segment_rows):
            self.split_out = split_out
            self.segment_rows = tuple(segment_rows)

        def unique_id(self):
            return ("shortcut_fp8_cublas_rescale", self.split_out, self.segment_rows)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, _weight_scales, input_scale, ws0, scales_rel = inputs
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                x, input_scale.reshape(1)
            )
            return _cublas_rescale_split(
                packed, weight, input_scale, ws0, scales_rel, self.split_out, x.dtype
            )

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0, dim_idx=0, gen_tuning_buckets=_BUCKETS, map_to_tuning_buckets=_bucket
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return MergedRunner, CublasSplitRunner, config


@functools.lru_cache(maxsize=None)
def _runners(split_out: int, segment_rows: tuple[int, ...]):
    merged_cls, cublas_cls, config = _tuning()
    return merged_cls(split_out, segment_rows), cublas_cls(split_out, segment_rows), config


def default_tactic(
    rows: int, n: int, k: int, segment_rows: Sequence[int]
) -> tuple[int, int, int, int, int] | None:
    """Return the first heuristic tactic whose CTAs never straddle two projections."""
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    for tactic in warp_mma.candidate_tactics(rows, n, k, True):
        tactic = warp_mma._tactic3(tactic)
        if fits(tactic, segment_rows):
            return tactic
    return None


@dataclass(frozen=True)
class MergedFp8Weights:
    """Packed weights and scale vectors for a merged FP8 projection."""

    weight: torch.Tensor
    weight_scales: torch.Tensor
    input_scale: torch.Tensor
    ws0: torch.Tensor
    scales_rel: torch.Tensor
    split_out: int
    segment_rows: tuple[int, ...]


def make_merged_fp8_scales(
    weight_scales: torch.Tensor,
    segment_rows: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute base scale ``ws0`` and per-column original weight scale vector."""
    ws = weight_scales.reshape(-1).float()
    ws0_val = ws[:1]
    ws0_safe = torch.where(ws0_val != 0, ws0_val, torch.ones_like(ws0_val)).contiguous()
    scales_col = torch.cat(
        [ws[i : i + 1].expand(sr) for i, sr in enumerate(segment_rows)]
    ).contiguous()
    if ws.is_cuda:
        _unit_scale_f32(ws.device)
    return ws0_safe, scales_col


def pack_merged_fp8_weights(parts: Sequence[Any], split_out: int) -> MergedFp8Weights:
    """Concatenate projection weights and precompute per-column rescale factors at load time."""
    parts = tuple(parts)
    if not parts:
        raise ValueError("parts must be non-empty")
    weights = [p.weight for p in parts]
    if weights[0].ndim != 2:
        raise ValueError("parts[0].weight must be a 2-D tensor")
    device = weights[0].device
    k = weights[0].shape[1]
    ref_in_scale = parts[0].input_scale
    if not (
        ref_in_scale.device == device
        and ref_in_scale.dtype == torch.float32
        and ref_in_scale.numel() == 1
    ):
        raise ValueError(
            "parts[0].input_scale must be a 1-element FP32 tensor on the weight device"
        )
    ref_in_flat = ref_in_scale.reshape(1)
    for idx, p in enumerate(parts):
        w = p.weight
        if not (
            w.ndim == 2
            and w.dtype == torch.float8_e4m3fn
            and w.device == device
            and w.is_contiguous()
            and w.shape[0] > 0
            and w.shape[1] == k
        ):
            raise ValueError(f"parts[{idx}].weight must be contiguous 2-D FP8 E4M3 with K={k}")
        ws = p.weight_scale
        if not (ws.device == device and ws.numel() == 1):
            raise ValueError(f"parts[{idx}].weight_scale must be a 1-element tensor on {device}")
        isc = p.input_scale
        if not (
            isc.device == device
            and isc.dtype == torch.float32
            and isc.numel() == 1
            and torch.equal(isc.reshape(1), ref_in_flat)
        ):
            raise ValueError(f"parts[{idx}].input_scale must match parts[0].input_scale")
    segment_rows = tuple(w.shape[0] for w in weights)
    if not (0 < split_out < sum(segment_rows)):
        raise ValueError(f"split_out={split_out} must lie inside (0, {sum(segment_rows)})")
    weight = torch.cat(weights)
    weight_scales = torch.cat([p.weight_scale.reshape(1) for p in parts]).float().contiguous()
    ws0, scales_rel = make_merged_fp8_scales(weight_scales, segment_rows)
    offset = 0
    for w in weights:
        w.data = weight[offset : offset + w.shape[0]]
        offset += w.shape[0]
    return MergedFp8Weights(
        weight=weight,
        weight_scales=weight_scales,
        input_scale=ref_in_scale,
        ws0=ws0,
        scales_rel=scales_rel,
        split_out=split_out,
        segment_rows=segment_rows,
    )


def run_merged_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_scale: torch.Tensor,
    ws0: torch.Tensor,
    scales_rel: torch.Tensor,
    split_out: int,
    segment_rows: tuple[int, ...],
    x_fp8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Execute merged FP8 GEMM for decode and medium row counts, or return ``None`` if unsupported."""
    if not (x.is_cuda and x.ndim == 2):
        return None
    rows = x.shape[0]
    n_tot = weight.shape[0]
    seg = tuple(segment_rows)
    _validate_scales_and_weight(
        x.device,
        x.shape[1],
        weight,
        input_scale,
        split_out,
        weight_scales=weight_scales,
        segment_rows=seg,
        ws0=ws0,
        scales_rel=scales_rel,
    )
    if x_fp8 is not None:
        if not (
            x_fp8.is_cuda
            and x_fp8.device == x.device
            and x_fp8.shape == x.shape
            and x_fp8.dtype == torch.float8_e4m3fn
            and x_fp8.is_contiguous()
        ):
            raise ValueError(
                "x_fp8 must be a contiguous CUDA FP8 E4M3 tensor matching x shape and device"
            )
    if rows == 0:
        return (
            torch.empty((0, split_out), dtype=x.dtype, device=x.device),
            torch.empty((0, n_tot - split_out), dtype=x.dtype, device=x.device),
        )
    if (
        (torch.is_grad_enabled() and x.requires_grad)
        or torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return None
    if x_fp8 is not None:
        if rows <= CUBLAS_RESCALE_MAX_ROWS:
            return _cublas_rescale_split(
                x_fp8, weight, input_scale, ws0, scales_rel, split_out, x.dtype
            )
        return None
    if rows > MAX_ROWS or x.data_ptr() % 16 != 0:
        return None
    from tensorrt_llm._torch.autotuner import AutoTuner

    merged_runner, cublas_runner, config = _runners(split_out, seg)
    inputs = [x, weight, weight_scales, input_scale, ws0, scales_rel]
    runner, tactic = AutoTuner.get().choose_one(_OP, [merged_runner, cublas_runner], config, inputs)
    if runner is cublas_runner:
        return cublas_runner(inputs, tactic=-1)
    if runner is merged_runner and tactic == -1:
        tactic = default_tactic(rows, n_tot, x.shape[1], seg)
        if tactic is None:
            return cublas_runner(inputs, tactic=-1)
    return runner(inputs, tactic=tactic)
