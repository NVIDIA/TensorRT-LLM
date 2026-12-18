# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's BF16 RMSNorm in one launch, with the bits of the PyTorch expression.

``rms_norm`` takes the FP32 mean of squares with an ATen reduction, rounds the normalized
row to BF16 and then multiplies by the BF16 weight. The kernel adds the squares in ATen's
order for the same row count (``aten_reduce``) and rounds at the same points.
"""

import functools
from collections.abc import Sequence
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32

from . import act_quant
from .act_quant import NONE, NVFP4, QuantConstants, quantize_vector, store_codes, store_scale
from .aten_reduce import VECTOR, mean_factor, vectorized_row_block
from .ptx_math import ENABLE_PDL, add_rn, mul_rn, rsqrt_approx

# Rows short enough to keep in registers between the sum and the output pass.
_KEEP_VECTORS = 16


@cute.jit
def aten_block_sum(
    total: Float32,
    partial: cute.Tensor,
    lane,
    block: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
):
    """ATen's ``block_x_reduce`` over the sums of lanes below ``block``; lane 0 gets the total.

    A shared-memory tree adds pairs down to one warp, then shuffles add at halving offsets.
    ``threads`` is the CTA width; lanes from ``block`` up only take part in the barriers.
    """
    if cutlass.const_expr(block > 32):
        if cutlass.const_expr(threads > block):
            if lane < block:
                partial[lane] = total
        else:
            partial[lane] = total
        for level in cutlass.range_constexpr(block.bit_length() - 6):
            offset = (block // 2) >> level
            cute.arch.sync_threads()
            if lane < offset:
                partial[lane] = add_rn(partial[lane], partial[lane + offset])
        cute.arch.sync_threads()
        total = partial[lane % 32]
    width = min(block, 32)
    for level in cutlass.range_constexpr(width.bit_length() - 1):
        total = add_rn(total, cute.arch.shuffle_sync_down(total, offset=(width // 2) >> level))
    return total


@cute.jit
def accumulate_squares(acc: cute.Tensor, values: cute.Tensor):
    """One ATen vector step: each lane sum adds the square of its element (exact for BF16)."""
    for i in cutlass.range_constexpr(VECTOR):
        acc[i] = add_rn(acc[i], mul_rn(values[i], values[i]))


def normalize_into(result, values, inv, w_vecs, j, weight=None):
    """Round the normalized vector to BF16, then apply the BF16 weight as ``rms_norm`` does.

    ``weight`` is the vector's weight already in registers; otherwise it is loaded.
    """
    if weight is None:
        weight = cute.make_rmem_tensor((VECTOR,), BFloat16)
        cute.autovec_copy(w_vecs[(None, j)], weight)
    normed = (values * inv).to(BFloat16).to(Float32)
    result.store((normed * weight.load().to(Float32)).to(BFloat16))


def store_normalized(values, inv, w_vecs, o_vecs, j, weight=None):
    result = cute.make_rmem_tensor((VECTOR,), BFloat16)
    normalize_into(result, values, inv, w_vecs, j, weight)
    cute.autovec_copy(result, o_vecs[(None, j)])


@cute.jit
def combine_lanes(acc: cute.Tensor):
    total = acc[0]
    for i in cutlass.range_constexpr(1, VECTOR):
        total = add_rn(total, acc[i])
    return total


class RowRmsNormKernel:
    """``block`` threads per row, as ATen reduces it; ``rows_per_cta`` rows per CTA.

    The normalized row is ``x``, or ``x`` FP32 rounded to BF16 first (``wide_input``), plus an
    optional addend: one BF16 tensor, or the BF16 sum of two, with one BF16 rounding per
    addition as the eager ``x + (a0 + a1)`` rounds. ``summed`` receives that row (``keep_sum``).
    ``quant`` also writes the output quantized for the next projection (``act_quant``).
    """

    def __init__(
        self,
        width: int,
        block: int,
        rows_per_cta: int,
        wide_input: bool = False,
        addends: int = 0,
        keep_sum: bool = False,
        quant: int = NONE,
    ):
        assert addends in (0, 1, 2) and (addends or not keep_sum)
        assert quant == NONE or width % 64 == 0
        self.width = width
        self.block = block
        self.rows_per_cta = rows_per_cta
        self.wide_input = wide_input
        self.addends = addends
        self.keep_sum = keep_sum
        self.quant = quant
        self.padded_cols = act_quant.padded_scale_cols(width)
        self.vectors = width // VECTOR
        self.iters = -(-self.vectors // block)
        self.keep = self.iters <= _KEEP_VECTORS

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        a0: Optional[cute.Tensor],
        a1: Optional[cute.Tensor],
        summed: Optional[cute.Tensor],
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
        factor: Float32,
        eps: Float32,
        stream,
    ):
        self.kernel(x, a0, a1, summed, weight, out, q_scale, q_data, q_sf, factor, eps).launch(
            grid=[cute.ceil_div(x.shape[0], self.rows_per_cta), 1, 1],
            block=[self.block, self.rows_per_cta, 1],
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    def _row_fragments(self):
        """Registers for one vector of ``x`` and of each addend."""
        raw = cute.make_rmem_tensor((VECTOR,), Float32 if self.wide_input else BFloat16)
        adds = [cute.make_rmem_tensor((VECTOR,), BFloat16) for _ in range(self.addends)]
        return raw, adds

    def _load_row(self, x_vecs, a_vecs, j, raw, adds):
        cute.autovec_copy(x_vecs[(None, j)], raw)
        for k in range(self.addends):
            cute.autovec_copy(a_vecs[k][(None, j)], adds[k])

    def _zero_row(self, raw, adds):
        # Zeros add +0 to a non-negative sum and leave it unchanged.
        raw.fill(0.0)
        for k in range(self.addends):
            adds[k].fill(0.0)

    def _row_values(self, raw, adds):
        """The row's vector to normalize, in FP32, rounded as the eager expression rounds."""
        values = cute.make_rmem_tensor((VECTOR,), Float32)
        if cutlass.const_expr(self.wide_input):
            values.store(raw.load().to(BFloat16).to(Float32))
        else:
            values.store(raw.load().to(Float32))
        if cutlass.const_expr(self.addends > 0):
            delta = cute.make_rmem_tensor((VECTOR,), Float32)
            delta.store(adds[0].load().to(Float32))
            if cutlass.const_expr(self.addends == 2):
                second = cute.make_rmem_tensor((VECTOR,), Float32)
                second.store(adds[1].load().to(Float32))
                for i in range(VECTOR):
                    delta[i] = add_rn(delta[i], second[i])
                delta.store(delta.load().to(BFloat16).to(Float32))
            for i in range(VECTOR):
                values[i] = add_rn(values[i], delta[i])
            values.store(values.load().to(BFloat16).to(Float32))
        return values

    def _output(self, result, values, inv, w_vecs, o_vecs, j, weight):
        normalize_into(result, values, inv, w_vecs, j, weight)
        cute.autovec_copy(result, o_vecs[(None, j)])

    def _output_reloaded(self, result, x_vecs, a_vecs, s_vecs, inv, w_vecs, o_vecs, j):
        """Reload one row vector when the row exceeds the register-keep limit."""
        if cutlass.const_expr(self.keep_sum):
            summed_frag = cute.make_rmem_tensor((VECTOR,), BFloat16)
            cute.autovec_copy(s_vecs[(None, j)], summed_frag)
            values = summed_frag.load().to(Float32)
        else:
            raw, adds = self._row_fragments()
            self._load_row(x_vecs, a_vecs, j, raw, adds)
            values = self._row_values(raw, adds).load()
        self._output(result, values, inv, w_vecs, o_vecs, j, None)

    def _quantize(self, qc, result):
        """Codes of the lane's output vector; every lane of the warp takes part."""
        values = cute.make_rmem_tensor((VECTOR,), Float32)
        values.store(result.load().to(Float32))
        return quantize_vector(qc, values)

    def _store_sum(self, values, s_vecs, j):
        rounded = cute.make_rmem_tensor((VECTOR,), BFloat16)
        rounded.store(values.load().to(BFloat16))
        cute.autovec_copy(rounded, s_vecs[(None, j)])

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        a0: Optional[cute.Tensor],
        a1: Optional[cute.Tensor],
        summed: Optional[cute.Tensor],
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
        factor: Float32,
        eps: Float32,
    ):
        lane, sub, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        partial = smem.allocate_tensor(
            Float32, cute.make_layout((self.rows_per_cta, self.block)), byte_alignment=16
        )
        scale = smem.allocate_tensor(
            Float32, cute.make_layout((self.rows_per_cta,)), byte_alignment=16
        )
        # The weight does not depend on the kernel before: load it ahead of the PDL wait.
        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        weights = [None] * self.iters
        if cutlass.const_expr(self.keep):
            for wi in cutlass.range_constexpr(self.iters):
                if cutlass.const_expr((wi + 1) * self.block <= self.vectors):
                    wfrag = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(w_vecs[(None, lane + wi * self.block)], wfrag)
                    weights[wi] = wfrag
        if cutlass.const_expr(ENABLE_PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        qc = None
        if cutlass.const_expr(self.quant != NONE):
            qc = QuantConstants(self.quant, q_scale)
        rows = x.shape[0]
        row = cta * self.rows_per_cta + sub
        # A padding row of the last CTA reads the final row and stores nothing.
        src = row
        if row >= rows:
            src = rows - 1
        x_vecs = cute.zipped_divide(x[src, None], (VECTOR,))
        a_vecs = [cute.zipped_divide(a[src, None], (VECTOR,)) for a in (a0, a1)[: self.addends]]
        s_vecs = None
        if cutlass.const_expr(self.keep_sum):
            s_vecs = cute.zipped_divide(summed[src, None], (VECTOR,))
        acc = cute.make_rmem_tensor((VECTOR,), Float32)
        acc.fill(0.0)
        kept = []
        for it in cutlass.range_constexpr(self.iters):
            j = lane + it * self.block
            full = (it + 1) * self.block <= self.vectors
            raw, adds = self._row_fragments()
            if cutlass.const_expr(full):
                self._load_row(x_vecs, a_vecs, j, raw, adds)
            else:
                self._zero_row(raw, adds)
                if j < self.vectors:
                    self._load_row(x_vecs, a_vecs, j, raw, adds)
            values = self._row_values(raw, adds)
            accumulate_squares(acc, values)
            if cutlass.const_expr(self.keep_sum):
                if row < rows:
                    if cutlass.const_expr(full) or j < self.vectors:
                        self._store_sum(values, s_vecs, j)
            if cutlass.const_expr(self.keep):
                kept.append(values)
        total = aten_block_sum(combine_lanes(acc), partial[sub, None], lane, self.block, self.block)
        if lane == 0:
            scale[sub] = rsqrt_approx(add_rn(mul_rn(total, factor), eps))
        cute.arch.sync_threads()
        inv = scale[sub]
        o_vecs = cute.zipped_divide(out[src, None], (VECTOR,))
        if row < rows:
            for out_it in cutlass.range_constexpr(self.iters):
                jo = lane + out_it * self.block
                full = (out_it + 1) * self.block <= self.vectors
                # Lanes past the row's end keep zeros: the quantizer's block maximum reads them.
                result = cute.make_rmem_tensor((VECTOR,), BFloat16)
                result.fill(0.0)
                if cutlass.const_expr(full):
                    if cutlass.const_expr(self.keep):
                        self._output(
                            result, kept[out_it].load(), inv, w_vecs, o_vecs, jo, weights[out_it]
                        )
                    else:
                        self._output_reloaded(
                            result, x_vecs, a_vecs, s_vecs, inv, w_vecs, o_vecs, jo
                        )
                else:
                    if jo < self.vectors:
                        if cutlass.const_expr(self.keep):
                            self._output(result, kept[out_it].load(), inv, w_vecs, o_vecs, jo, None)
                        else:
                            self._output_reloaded(
                                result, x_vecs, a_vecs, s_vecs, inv, w_vecs, o_vecs, jo
                            )
                if cutlass.const_expr(self.quant != NONE):
                    code, byte = self._quantize(qc, result)
                    if cutlass.const_expr(full) or jo < self.vectors:
                        store_codes(self.quant, q_data, row, jo, code)
                        if cutlass.const_expr(self.quant == NVFP4):
                            if jo % 4 == 0:
                                store_scale(q_sf, row, jo, self.padded_cols, byte)
            if cutlass.const_expr(self.quant == NVFP4):
                # The swizzle pads the scales to 128 rows; row r zeros rows + r, rows + r + rows, ...
                padded = (rows + 127) // 128 * 128
                for prow in cutlass.range(rows + row, padded, rows, unroll=1):
                    for zi in cutlass.range_constexpr(self.iters):
                        jz = lane + zi * self.block
                        if (
                            cutlass.const_expr((zi + 1) * self.block <= self.vectors)
                            or jz < self.vectors
                        ):
                            if jz % 4 == 0:
                                store_scale(q_sf, prow, jz, self.padded_cols, Int32(0))


RowRmsNormKernel.kernel.set_name_prefix(
    RowRmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile(
    width: int,
    block: int,
    rows_per_cta: int,
    wide_input: bool,
    addends: int,
    keep_sum: bool,
    quant: int,
):
    # Sizes stay symbolic in the compiled signature (and kernel name); the kernel object
    # carries the width it loops over.
    rows, cols = cute.sym_int(), cute.sym_int(divisibility=VECTOR)

    def matrix(dtype=BFloat16, align=8, width=cols):
        return cute.runtime.make_fake_tensor(
            dtype,
            (rows, width),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=align,
        )

    quantized = (None, None, None)
    if quant != act_quant.NONE:
        code_type = Int32 if quant == act_quant.FP8 else cutlass.Int16
        quantized = (
            cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                code_type, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
            ),
            cute.runtime.make_fake_compact_tensor(cutlass.Int8, (cute.sym_int(),), assumed_align=4)
            if quant == act_quant.NVFP4
            else None,
        )
    return cute.compile(
        RowRmsNormKernel(width, block, rows_per_cta, wide_input, addends, keep_sum, quant),
        matrix(Float32, 16) if wide_input else matrix(),
        matrix() if addends > 0 else None,
        matrix() if addends > 1 else None,
        matrix() if keep_sum else None,
        cute.runtime.make_fake_compact_tensor(BFloat16, (cols,), assumed_align=8),
        matrix(),
        *quantized,
        Float32(1.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rms_norm_expr(row: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute BF16 RMSNorm preserving the intermediate BF16 rounding point."""
    inv = torch.rsqrt(row.float().square().mean(dim=-1, keepdim=True) + eps)
    return (row.float() * inv).to(weight.dtype) * weight


def _rows_ok(t: torch.Tensor, shape: tuple[int, int], dtype: torch.dtype, align: int) -> bool:
    return (
        t.dtype == dtype
        and t.shape == shape
        and t.stride(-1) == 1
        and t.stride(0) >= 0
        and t.stride(0) % VECTOR == 0
        and t.data_ptr() % align == 0
    )


def supports_row_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    addends: Sequence[torch.Tensor] = (),
    out: Optional[torch.Tensor] = None,
    quant: int = NONE,
    q_scale: Optional[torch.Tensor] = None,
) -> bool:
    """Return True when ``RowRmsNormKernel`` supports these inputs."""
    if not (
        x.is_cuda
        and x.ndim == 2
        and x.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype == torch.bfloat16
        and weight.shape == x.shape[-1:]
        and weight.device == x.device
        and weight.is_contiguous()
        and weight.data_ptr() % 8 == 0
        and len(addends) <= 2
        and vectorized_row_block(x.shape[0], x.shape[1]) is not None
    ):
        return False
    wide = x.dtype == torch.float32
    shape = (x.shape[0], x.shape[1])
    if not _rows_ok(x, shape, x.dtype, 16 if wide else 8):
        return False
    others = list(addends) + ([out] if out is not None else [])
    if not all(t.device == x.device and _rows_ok(t, shape, torch.bfloat16, 8) for t in others):
        return False
    if quant != NONE:
        if not (
            x.shape[1] % 64 == 0
            and (out is None or (out.is_contiguous() and out.data_ptr() % 16 == 0))
            and q_scale is not None
            and q_scale.is_cuda
            and q_scale.device == x.device
            and q_scale.dtype == torch.float32
            and q_scale.numel() == 1
        ):
            return False
    if out is not None:
        if x.shape[0] > 1 and out.stride(0) < x.shape[1]:
            return False
        live = [x, weight, *addends]
        if quant != NONE and q_scale is not None:
            live.append(q_scale)
        if any(act_quant.tensors_overlap(out, src) for src in live):
            return False
    return True


def launch_row_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    addends: Sequence[torch.Tensor] = (),
    keep_sum: bool = False,
    out: Optional[torch.Tensor] = None,
    quant: int = NONE,
    q_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run ``RowRmsNormKernel`` and return ``(out, summed, q_data, q_sf)``."""
    rows, width = x.shape
    block = vectorized_row_block(rows, width)
    if out is None:
        out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    summed = torch.empty_like(out) if keep_sum else None
    padded = tuple(addends) + (None,) * (2 - len(addends))
    q_data, q_sf = None, None
    q_args = (None, None, None)
    if quant == act_quant.FP8:
        q_data = act_quant.alloc_fp8(rows, width, x.device)
        q_args = (q_scale.reshape(1), q_data.view(torch.int32), None)
    elif quant == act_quant.NVFP4:
        q_data, q_sf = act_quant.alloc_nvfp4(rows, width, x.device)
        q_args = (q_scale.reshape(1), q_data.view(torch.int16), q_sf.view(torch.int8))
    kernel = _compile(
        width, block, max(1, 128 // block), x.dtype == torch.float32, len(addends), keep_sum, quant
    )
    kernel(x, *padded, summed, weight, out, *q_args, mean_factor(rows, width), eps)
    return out, summed, q_data, q_sf
