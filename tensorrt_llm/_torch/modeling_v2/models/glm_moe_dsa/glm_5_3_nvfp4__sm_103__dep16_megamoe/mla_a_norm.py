# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA A-side of a GLM-5.3 decode layer after ``fused_a`` in one kernel (SM103).

``kv_a_proj_with_mqa`` (the fused A projection) leaves one BF16 row ``[q_a (2048) | kv_a (512) | k_pe (64)]`` per
token. The built-in DSA projection then runs three kernels on two streams: FlashInfer's CuTe DSL ``RMSNormKernel`` on
the ``q_a`` slice (main stream), the same kernel on the ``kv_a`` slice (aux stream, joined by an event) and PyTorch's
``cat`` of the normalized ``kv_a`` with ``k_pe`` into the latent cache row. ``MlaANormKernel`` computes, per token row
``t``,

    q[t]      = bf16(x_q * rsqrt(sum(x_q * x_q) / 2048 + eps_q) * (w_q + 0))      x_q = fp32(a[t, 0:2048])
    latent[t] = [bf16(x_kv * rsqrt(sum(x_kv * x_kv) / 512 + eps_kv) * (w_kv + 0)) | a[t, 2560:2624]]

with ``RMSNormKernel``'s arithmetic: each sum of squares is FlashInfer's ``row_reduce_sum_multirow`` over that kernel's
per-thread column sets (32 threads per row at both widths, 8-element vectors, thread ``l`` holding the vectors
``l, l + 32, ...``) in the same element order, the same ``rsqrt`` (fast math) and the same products. The outputs are
bit for bit the three kernels'; the latent row is a copy of the normalized ``kv_a`` and ``k_pe``.

One CTA per token row, two warps: warp 0 normalizes ``q_a``, warp 1 normalizes ``kv_a`` and copies ``k_pe``. With PDL
the kernel releases its dependents at entry and loads both norm weights before its ``griddepcontrol.wait``: a
dependent reads the outputs only after its own wait, which returns once this grid has completed (and this grid
completes only after its own wait on the A projection). The entry release lets q_b's CTAs launch while the A projection
still streams, so they fill their weight rings on the free SMs (q_b's PDL prologue) instead of launching once the A
projection has ended: GB300 microbenchmark, fused_a -> a_norm -> q_b -> w_uk after a PDL predecessor,
22.76 / 23.50 / 28.65 -> 21.01 / 21.95 / 27.88 us at 12 / 16 / 24 rows, every output bit for bit (launch order only).
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow

_VEC = 8  # BF16 elements per 16-byte vector
_WARP = 32


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


@cute.jit
def _sum_partials(mP: cute.Tensor, row, v, dst: cute.Tensor, num_partials: cutlass.Constexpr[int]):
    """Vector ``v`` of ``row`` from split-K FP32 partials [S, M, W]: summed in split order, rounded to BF16 once."""
    acc = cute.make_rmem_tensor((_VEC,), Float32)
    cute.autovec_copy(_aligned(cute.zipped_divide(mP[0, row, None], (_VEC,))[(None,), v], 32), acc)
    for s in cutlass.range_constexpr(1, num_partials):
        term = cute.make_rmem_tensor((_VEC,), Float32)
        cute.autovec_copy(
            _aligned(cute.zipped_divide(mP[s, row, None], (_VEC,))[(None,), v], 32), term
        )
        acc.store(acc.load() + term.load())
    dst.store(acc.load().to(cutlass.BFloat16))


def _reference_geometry(width: int):
    """FlashInfer RMSNormKernel's per-row geometry for a BF16 row of ``width``: (threads per row, vector blocks)."""
    reference = RMSNormKernel(cutlass.BFloat16, width, weight_bias=0.0)
    if reference.cluster_n != 1 or reference.vec_size != _VEC or reference.weight_bias != 0.0:
        raise ValueError(f"RMSNormKernel at H={width} is not the one-CTA, 8-element-vector kernel")
    if reference.threads_per_row != _WARP or reference.warps_per_row != 1:
        raise ValueError(f"RMSNormKernel at H={width} does not reduce a row in one warp")
    if reference.threads_per_row * reference.num_vec_blocks * _VEC != width:
        raise ValueError(f"RMSNormKernel at H={width} does not cover the row exactly")
    return reference.threads_per_row, reference.num_vec_blocks


class MlaANormKernel:
    """q_a RMSNorm, kv_a RMSNorm and the latent row of a fused A-projection row, one CTA per row.

    Args:
        q_width: ``q_lora_rank`` (2048).
        kv_width: ``kv_lora_rank`` (512).
        rope_width: ``qk_rope_head_dim`` (64).
        num_partials: 0: the input is the BF16 A-projection rows [M, W]. S > 0: the input is the A projection's S
            FP32 split-K partials [S, M, W], summed here in split order and rounded to BF16 once (cuBLAS's
            split-K reduce: same bits).
    """

    def __init__(self, q_width: int, kv_width: int, rope_width: int, num_partials: int = 0):
        _, self.q_blocks = _reference_geometry(q_width)
        _, self.kv_blocks = _reference_geometry(kv_width)
        if rope_width % _VEC != 0 or rope_width // _VEC > _WARP:
            raise ValueError(f"rope width {rope_width} is not whole vectors of one warp")
        self.q_width = q_width
        self.kv_width = kv_width
        self.rope_width = rope_width
        self.row_width = q_width + kv_width + rope_width
        self.latent_width = kv_width + rope_width
        self.num_partials = num_partials

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        M: Int64,
        eps_q: Float32,
        eps_kv: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mA, mWq, mWkv, mQ, mLatent, eps_q, eps_kv, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[2 * _WARP, 1, 1],
            smem=64,
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mWq: cute.Tensor,
        mWkv: cute.Tensor,
        mQ: cute.Tensor,
        mLatent: cute.Tensor,
        eps_q: Float32,
        eps_kv: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()
        if cutlass.const_expr(enable_pdl):
            # Release at entry: the dependents still wait for this grid's completion before reading its outputs.
            cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % _WARP

        q_width: cutlass.Constexpr[int] = self.q_width
        kv_width: cutlass.Constexpr[int] = self.kv_width
        rope_vectors: cutlass.Constexpr[int] = self.rope_width // _VEC
        q_blocks: cutlass.Constexpr[int] = self.q_blocks
        kv_blocks: cutlass.Constexpr[int] = self.kv_blocks

        smem = cutlass.utils.SmemAllocator()
        # row_reduce_sum_multirow's buffer (unused with one warp per row and no cluster).
        reduction_buffer = smem.allocate_tensor(Float32, cute.make_layout((1, 1)), byte_alignment=4)

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        num_partials: cutlass.Constexpr[int] = self.num_partials
        gA = (
            cute.zipped_divide(mA[row, None], (_VEC,))
            if cutlass.const_expr(num_partials == 0)
            else None
        )

        gWq = cute.zipped_divide(mWq, (_VEC,))
        gWkv = cute.zipped_divide(mWkv, (_VEC,))
        gQ = cute.zipped_divide(mQ[row, None], (_VEC,))
        gLatent = cute.zipped_divide(mLatent[row, None], (_VEC,))
        kv_first: cutlass.Constexpr[int] = q_width // _VEC
        rope_first: cutlass.Constexpr[int] = (q_width + kv_width) // _VEC
        latent_rope_first: cutlass.Constexpr[int] = kv_width // _VEC

        if warp_idx == 0:
            # q_a: FlashInfer's thread `lane` of the row holds the vectors lane + b * 32, b = 0 .. q_blocks - 1.
            w_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                v = lane + b * _WARP
                cute.copy(bf16_atom, _aligned(gWq[(None,), v], vec_bytes), w_vec[None, b])
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            x_vec = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(q_blocks):
                if cutlass.const_expr(num_partials == 0):
                    v = lane + b * _WARP
                    cute.copy(bf16_atom, _aligned(gA[(None,), v], vec_bytes), x_vec[None, b])
                else:
                    _sum_partials(mA, row, lane + b * _WARP, x_vec[None, b], num_partials)
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, _WARP, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(q_width)
            rstd = cute.math.rsqrt(mean_sq + eps_q, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, q_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(q_blocks):
                v = lane + b * _WARP
                cute.copy(bf16_atom, out[None, b], _aligned(gQ[(None,), v], vec_bytes))
        else:
            # kv_a: the same geometry at H = kv_width; then k_pe copied after the normalized kv_a.
            w_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                v = lane + b * _WARP
                cute.copy(bf16_atom, _aligned(gWkv[(None,), v], vec_bytes), w_vec[None, b])
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
            x_vec = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            for b in cutlass.range_constexpr(kv_blocks):
                if cutlass.const_expr(num_partials == 0):
                    v = kv_first + lane + b * _WARP
                    cute.copy(bf16_atom, _aligned(gA[(None,), v], vec_bytes), x_vec[None, b])
                else:
                    _sum_partials(
                        mA, row, kv_first + lane + b * _WARP, x_vec[None, b], num_partials
                    )
            pe_vec = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            if lane < rope_vectors:
                if cutlass.const_expr(num_partials == 0):
                    cute.copy(
                        bf16_atom, _aligned(gA[(None,), rope_first + lane], vec_bytes), pe_vec
                    )
                else:
                    _sum_partials(mA, row, rope_first + lane, pe_vec, num_partials)
            x = x_vec.load().to(Float32)
            x_sq = x * x
            sum_sq = row_reduce_sum_multirow(x_sq, _WARP, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(kv_width)
            rstd = cute.math.rsqrt(mean_sq + eps_kv, fastmath=True)
            w = w_vec.load().to(Float32)
            y = x * rstd * (w + Float32(0.0))
            out = cute.make_rmem_tensor((_VEC, kv_blocks), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            for b in cutlass.range_constexpr(kv_blocks):
                v = lane + b * _WARP
                cute.copy(bf16_atom, out[None, b], _aligned(gLatent[(None,), v], vec_bytes))
            if lane < rope_vectors:
                cute.copy(
                    bf16_atom,
                    pe_vec,
                    _aligned(gLatent[(None,), latent_rope_first + lane], vec_bytes),
                )


@functools.cache
def mla_a_norm_matches_flashinfer(device_index: int, q_width: int, kv_width: int) -> bool:
    """Whether FlashInfer's norms on this device run the CuTe DSL ``RMSNormKernel`` geometry this kernel copies."""
    import flashinfer.norm

    use_cuda_norm = getattr(flashinfer.norm, "_use_cuda_norm", None)
    device = torch.device("cuda", device_index)
    if use_cuda_norm is None or use_cuda_norm(device):
        return False
    try:
        with torch.cuda.device(device):
            _reference_geometry(q_width)
            _reference_geometry(kv_width)
    except ValueError:
        return False
    return True


@functools.cache
def _compile(q_width: int, kv_width: int, rope_width: int, enable_pdl: bool, num_partials: int = 0):
    kernel_obj = MlaANormKernel(q_width, kv_width, rope_width, num_partials)
    sym_m = cute.sym_int(64)
    row_width = q_width + kv_width + rope_width
    if num_partials == 0:
        a_fake = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (sym_m, row_width),
            (cute.sym_int64(divisibility=_VEC), 1),
            assumed_align=16,
        )
    else:
        a_fake = cute.runtime.make_fake_compact_tensor(
            Float32, (num_partials, sym_m, row_width), stride_order=(2, 1, 0), assumed_align=32
        )
    wq_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (q_width,), assumed_align=16)
    wkv_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (kv_width,), assumed_align=16
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, q_width), stride_order=(1, 0), assumed_align=16
    )
    latent_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, kv_width + rope_width), stride_order=(1, 0), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    # Same compile options as FlashInfer's norm kernels.
    return cute.compile(
        kernel_obj,
        a_fake,
        wq_fake,
        wkv_fake,
        q_fake,
        latent_fake,
        Int64(1),
        Float32(1e-6),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def mla_a_norm(
    a: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_eps: float,
    kv_eps: float,
    rope_width: int,
    *,
    enable_pdl: bool,
    q_out: torch.Tensor = None,
    latent_out: torch.Tensor = None,
    partials: torch.Tensor = None,
):
    """Normalize the q_a and kv_a slices of fused A-projection rows and build their latent rows.

    Same bits as ``flashinfer.norm.rmsnorm`` on ``a[:, :Q]`` and on ``a[:, Q:Q + KV]`` followed by
    ``torch.cat([kv_normed, a[:, Q + KV:]], -1)``.

    Args:
        a: Fused A-projection rows [M, Q + KV + R], BF16, unit column stride, 16-byte aligned rows.
        q_weight: q_a RMSNorm weight [Q], BF16, contiguous.
        kv_weight: kv_a RMSNorm weight [KV], BF16, contiguous.
        q_eps / kv_eps: The norms' epsilons.
        rope_width: R.
        enable_pdl: Launch with programmatic dependent launch.

        partials: Instead of ``a`` (pass None), the A projection's split-K FP32 partials [S, M, Q + KV + R],
            contiguous: the rows are their in-order sum rounded to BF16 (cuBLAS's split-K reduce bit for bit).

    Returns:
        ``(q, latent)``: [M, Q] and [M, KV + R], BF16, contiguous.
    """
    num_partials = 0
    if partials is not None:
        num_partials = partials.shape[0]
        if partials.dtype != torch.float32 or partials.dim() != 3 or not partials.is_contiguous():
            raise ValueError(
                f"split-K partials must be contiguous FP32 [S, M, W], got {partials.dtype}"
            )
        a = partials
        num_rows = partials.shape[1]
    else:
        num_rows = a.shape[0]
    q_width, kv_width = q_weight.shape[0], kv_weight.shape[0]
    if q_out is None:
        q_out = torch.empty((num_rows, q_width), dtype=torch.bfloat16, device=a.device)
    if latent_out is None:
        latent_out = torch.empty(
            (num_rows, kv_width + rope_width), dtype=torch.bfloat16, device=a.device
        )
    if num_rows == 0:
        return q_out, latent_out
    kernel = _compile(q_width, kv_width, rope_width, bool(enable_pdl), num_partials)
    kernel(a, q_weight, kv_weight, q_out, latent_out, num_rows, q_eps, kv_eps)
    return q_out, latent_out


__all__ = ["MlaANormKernel", "mla_a_norm", "mla_a_norm_matches_flashinfer"]
