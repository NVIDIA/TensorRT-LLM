# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's post-attention residual add + RMSNorm, one CTA per token row (SM103).

The decoder layer's ``post_attention_layernorm(attn_out, residual)`` runs FlashInfer's CuTe DSL
``FusedAddRMSNormKernel``: at H = 6144 two rows per 128-thread CTA, each thread loading twelve 8-element vectors of
the input and of the residual, the weight loaded after its ``griddepcontrol.wait`` and its dependents released only
after its last store. ``AddRMSNormKernel`` computes the same, per token row ``t``,

    h           = fp32(x[t]) + fp32(residual[t])
    residual[t] = bf16(h)
    x[t]        = bf16(h * rsqrt(sum(h * h) / H + eps) * (weight + 0))

with that kernel's arithmetic: the sum of squares is FlashInfer's ``row_reduce_sum_multirow`` over its per-thread
column sets (64 threads per row, thread ``l`` holding the vectors ``l, l + 64, ...``) in the same element order. The
outputs are bit for bit FlashInfer's, signed zeros included.

One CTA per row with one 8-element vector of the input and of the residual per thread (768 threads at H = 6144), so a
row's loads are all in flight at once; ``h`` goes through shared memory to the 64 threads that take FlashInfer's
column sets for the reduction (the other warps only meet the reduction's block barrier). With PDL the kernel loads the
norm weight before its ``griddepcontrol.wait`` and releases its dependents after its last store (an earlier release
let the MoE kernels behind it launch early and slowed the 12-row step).

O48: at 33-48 rows o_proj runs as cuBLAS's own split-K chain (S = 3, ceil partition) of FP32 partials
(``attn_gemm``), and this kernel takes the partials instead of the BF16 attention output: per 8-element vector
``x = bf16(((p0 + p1) + p2))`` in FP32 (cuBLAS's ``splitKreduce`` / ``splitk_reduce`` order, one rounding), then the
same add + RMSNorm. The rows of ``x`` (never written by o_proj then) receive the normalized output as before, so the
outputs are bit for bit cuBLAS's split-K GEMM + its reduce + FlashInfer's norm, and the reduce launch disappears.
"""

import functools
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow

from .kernels.stream_gemm.ptx import prefetch_l2_bulk as _prefetch_l2_bulk

_VEC = 8  # BF16 elements per 16-byte vector
#: L2 prefetch request size: the router-weight prefetch is split into 2 KB requests spread over the CTAs' threads;
#: the router weight (256 x 6144 BF16, 3 MB) is 1536 of them.
_PF_CHUNK = 2048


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
    """Vector ``v`` of ``row`` from split-K FP32 partials [S, M, H]: summed in split order, rounded to BF16 once
    (``mla_a_norm._sum_partials``: the first partial, then each later one added, as ``splitk_reduce``)."""
    acc = cute.make_rmem_tensor((_VEC,), Float32)
    cute.autovec_copy(_aligned(cute.zipped_divide(mP[0, row, None], (_VEC,))[(None,), v], 32), acc)
    for s in cutlass.range_constexpr(1, num_partials):
        term = cute.make_rmem_tensor((_VEC,), Float32)
        cute.autovec_copy(
            _aligned(cute.zipped_divide(mP[s, row, None], (_VEC,))[(None,), v], 32), term
        )
        acc.store(acc.load() + term.load())
    dst.store(acc.load().to(cutlass.BFloat16))


class AddRMSNormKernel:
    """Residual add + RMSNorm of BF16 token rows, FusedAddRMSNormKernel's numerics, one CTA per row."""

    def __init__(
        self, hidden_size: int, num_threads: int, prefetch: bool = False, num_partials: int = 0
    ):
        self.prefetch = prefetch
        # 0: the input is the BF16 rows ``mX``. S > 0: the input is S FP32 split-K partials ``mP`` [S, M, H], summed
        # in split order and rounded to BF16 once; ``mX`` is then only written (the normalized output).
        self.num_partials = num_partials
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
        if reference.cluster_n != 1 or reference.vec_size != _VEC:
            raise ValueError(
                f"hidden size {hidden_size} does not map to one CTA per row with 8-element vectors in "
                "FusedAddRMSNormKernel"
            )
        num_vectors = hidden_size // _VEC
        if num_vectors % num_threads != 0 or num_threads % 32 != 0:
            raise ValueError(
                f"{num_threads} threads do not tile the {num_vectors} vectors of a row"
            )
        if reference.threads_per_row > num_threads:
            raise ValueError("the row reduction needs more threads than the CTA has")
        if reference.threads_per_row * reference.num_vec_blocks * _VEC != hidden_size:
            raise ValueError("FusedAddRMSNormKernel does not cover the row exactly")
        self.H = hidden_size
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads
        self.weight_bias = reference.weight_bias
        self.ref_threads_per_row = reference.threads_per_row
        self.ref_warps_per_row = reference.warps_per_row
        self.ref_vec_blocks = reference.num_vec_blocks

    def _smem_size_in_bytes(self) -> int:
        return self.H * 4 + self.ref_warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mP: cute.Tensor,
        M: Int64,
        eps: Float32,
        pf_addr: Int64,
        pf_chunks: Int32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mX, mResidual, mW, mP, eps, pf_addr, pf_chunks, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mP: cute.Tensor,
        eps: Float32,
        pf_addr: Int64,
        pf_chunks: Int32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        if cutlass.const_expr(self.prefetch):
            # Warm L2 with the next MoE router's weight (a parameter: requested before the wait, so the bytes
            # arrive while the attention's last kernels finish). Chunk c = row + rows * thread, 2 KB each, so every
            # CTA issues its share and no thread issues more than one. Outputs are untouched.
            grid_rows, _, _ = cute.arch.grid_dim()
            c = Int32(row) + Int32(grid_rows) * Int32(tidx)
            if c < pf_chunks:
                _prefetch_l2_bulk(pf_addr + Int64(c) * Int64(_PF_CHUNK), Int32(_PF_CHUNK))

        H = self.H
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        gW = cute.zipped_divide(mW, (_VEC,))
        gX = cute.zipped_divide(mX[row, None], (_VEC,))
        gResidual = cute.zipped_divide(mResidual[row, None], (_VEC,))

        # The norm weight is a parameter, written before any forward: load it before the wait.
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        # PDL: the input (the attention output) and the residual come from earlier grids; read them only after the
        # wait. Dependents read this kernel's outputs only after their own wait.
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()

        x_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        residual_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        num_partials: cutlass.Constexpr[int] = self.num_partials
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            if cutlass.const_expr(num_partials == 0):
                cute.copy(bf16_atom, _aligned(gX[(None,), v], vec_bytes), x_vec[None, i])
            else:
                # O48: the o_proj output is the in-order sum of its split-K partials, rounded once.
                _sum_partials(mP, row, v, x_vec[None, i], num_partials)
            cute.copy(bf16_atom, _aligned(gResidual[(None,), v], vec_bytes), residual_vec[None, i])

        h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
            h = x_vec[None, i].load().to(Float32) + residual_vec[None, i].load().to(Float32)
            h_vec[None, i].store(h)
            residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            residual_out.store(h.to(cutlass.BFloat16))
            cute.copy(bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes))
            cute.autovec_copy(h_vec[None, i], vH[(None,), v])

        cute.arch.barrier()

        # Sum of squares as FusedAddRMSNormKernel computes it: thread t of the first ref_threads_per_row threads
        # holds FlashInfer thread t's columns, vector blocks in order.
        if warp_idx < ref_warps_per_row:
            fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
            for b in cutlass.range_constexpr(ref_vec_blocks):
                cute.autovec_copy(vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b])
            h_rows = fragment.load()
            h_sq = h_rows * h_rows
            sum_sq = row_reduce_sum_multirow(h_sq, ref_threads_per_row, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(H)
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
            if tidx == 0:
                sRstd[0] = rstd
        else:
            # The reduction's block barrier.
            if cutlass.const_expr(ref_warps_per_row > 1):
                cute.arch.barrier()

        cute.arch.barrier()
        rstd = sRstd[0]

        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            w = w_vec[None, i].load().to(Float32)
            y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
            out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            cute.copy(bf16_atom, out, _aligned(gX[(None,), v], vec_bytes))
        # Released after the last store, as FlashInfer's kernel does: releasing right after the wait let the MoE
        # kernels behind it launch early and cost +0.16 ms per step at 12 rows per rank.
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _num_threads(hidden_size: int, ref_threads_per_row: int) -> int:
    """The largest CTA (at most 1024 threads, whole warps) giving each thread whole vectors."""
    num_vectors = hidden_size // _VEC
    for warps in range(32, 0, -1):
        threads = warps * 32
        if num_vectors % threads == 0 and threads >= ref_threads_per_row:
            return threads
    return 0


@functools.cache
def add_rmsnorm_matches_flashinfer(device_index: int, hidden_size: int) -> bool:
    """Whether ``flashinfer.norm.fused_add_rmsnorm`` runs the kernel whose numerics this one copies."""
    import flashinfer.norm

    use_cuda_norm = getattr(flashinfer.norm, "_use_cuda_norm", None)
    device = torch.device("cuda", device_index)
    if use_cuda_norm is None or use_cuda_norm(device) or hidden_size % _VEC != 0:
        return False
    with torch.cuda.device(device):
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    return (
        reference.cluster_n == 1
        and reference.vec_size == _VEC
        and reference.weight_bias == 0.0
        and reference.threads_per_row * reference.num_vec_blocks * _VEC == hidden_size
        and _num_threads(hidden_size, reference.threads_per_row) > 0
    )


@functools.cache
def _compile(hidden_size: int, enable_pdl: bool, prefetch: bool = False, num_partials: int = 0):
    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    kernel_obj = AddRMSNormKernel(
        hidden_size, _num_threads(hidden_size, reference.threads_per_row), prefetch, num_partials
    )
    sym_m = cute.sym_int(64)
    x_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    r_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    if num_partials == 0:
        p_fake = x_fake  # not read: the plain kernel is passed ``x`` here
    else:
        p_fake = cute.runtime.make_fake_compact_tensor(
            Float32, (num_partials, sym_m, hidden_size), stride_order=(2, 1, 0), assumed_align=32
        )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        x_fake,
        r_fake,
        w_fake,
        p_fake,
        Int64(1),
        Float32(1e-6),
        Int64(0),
        Int32(0),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
    prefetch: Optional[Tuple[int, int]] = None,
    partials: Optional[torch.Tensor] = None,
) -> None:
    """``flashinfer.norm.fused_add_rmsnorm(x, residual, weight, eps)``, same bits: ``residual <- x + residual``,
    ``x <- RMSNorm(residual)``, in place. ``x``, ``residual``: [M, H] BF16 contiguous; ``weight``: [H] BF16.
    ``prefetch`` = (address, bytes): also request that region into L2 (2 KB requests; bytes a multiple of 2 KB).
    ``partials`` (O48): FP32 [S, M, H] contiguous split-K partials whose in-order sum, rounded to BF16, is the input
    (cuBLAS's split-K reduce, same bits); ``x`` is then not read, only written."""
    num_rows, hidden_size = x.shape
    if num_rows == 0:
        return
    num_partials = 0
    p = x
    if partials is not None:
        if (
            partials.dtype != torch.float32
            or partials.dim() != 3
            or tuple(partials.shape[1:]) != (num_rows, hidden_size)
            or not partials.is_contiguous()
            or partials.data_ptr() % 32 != 0
        ):
            raise ValueError(
                f"split-K partials must be contiguous FP32 [S, {num_rows}, {hidden_size}]"
            )
        num_partials = partials.shape[0]
        p = partials
    if prefetch is not None:
        chunks = prefetch[1] // _PF_CHUNK
        _compile(hidden_size, bool(enable_pdl), True, num_partials)(
            x, residual, weight, p, num_rows, eps, prefetch[0], chunks
        )
        return
    _compile(hidden_size, bool(enable_pdl), False, num_partials)(
        x, residual, weight, p, num_rows, eps, 0, 0
    )


__all__ = ["AddRMSNormKernel", "add_rmsnorm", "add_rmsnorm_matches_flashinfer"]


_post_norm_logged = False
_DECODE_MAX_ROWS = 256


def _post_norm_forward(self, hidden_states, residual=..., return_norm_out=False):
    """``RMSNorm.forward`` of a post-attention norm: ``AddRMSNormKernel`` where it is FlashInfer's plain BF16
    ``fused_add_rmsnorm`` on decode rows; every other call runs the module's own forward.

    O48: when ``hidden_states`` is an o_proj output whose split-K partials ``attn_gemm`` left unreduced, the kernel
    sums them (``partials``); any other call first has them reduced into the output (``splitk_reduce``)."""
    from . import attn_gemm as _ag

    pending = _ag.o48_take()
    plain = (
        isinstance(residual, torch.Tensor)
        and not return_norm_out
        and self.__dict__.get("_d32a_plain", False)
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and 0 < hidden_states.shape[0] <= _DECODE_MAX_ROWS
        and hidden_states.shape[1] == self.weight.shape[0]
        and hidden_states.is_contiguous()
        and residual.dtype == torch.bfloat16
        and residual.shape == hidden_states.shape
        and residual.is_contiguous()
        and not _is_torch_compiling()
    )
    if pending is not None:
        if plain and pending.is_input(hidden_states):
            if pending.deferred:
                # The o_proj output was never written: this kernel sums its partials and writes the normalized rows.
                add_rmsnorm(
                    hidden_states,
                    residual,
                    self.weight,
                    self.variance_epsilon,
                    enable_pdl=_enable_pdl(),
                    prefetch=self.__dict__.get("_la_router_prefetch"),
                    partials=pending.partials,
                )
                return hidden_states, residual
            # Eager check of the hand-off: the partials form into scratch, then the plain form in place; the o_proj
            # module defers its reduce to this kernel only after the two agree bit for bit.
            x_check = torch.empty_like(hidden_states)
            residual_check = residual.clone()
            add_rmsnorm(
                x_check,
                residual_check,
                self.weight,
                self.variance_epsilon,
                enable_pdl=_enable_pdl(),
                partials=pending.partials,
            )
            add_rmsnorm(
                hidden_states,
                residual,
                self.weight,
                self.variance_epsilon,
                enable_pdl=_enable_pdl(),
                prefetch=self.__dict__.get("_la_router_prefetch"),
            )
            pending.record(
                torch.equal(x_check.view(torch.int16), hidden_states.view(torch.int16))
                and torch.equal(residual_check.view(torch.int16), residual.view(torch.int16))
            )
            return hidden_states, residual
        pending.unconsumed()
    if plain:
        add_rmsnorm(
            hidden_states,
            residual,
            self.weight,
            self.variance_epsilon,
            enable_pdl=_enable_pdl(),
            prefetch=self.__dict__.get("_la_router_prefetch"),
        )
        global _post_norm_logged
        if not _post_norm_logged:
            _post_norm_logged = True
            from tensorrt_llm.logger import logger

            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: post-attention add + RMSNorm one CTA per row, "
                f"{hidden_states.shape[0]} rows"
            )
        return hidden_states, residual
    return type(self).forward(self, hidden_states, residual, return_norm_out=return_norm_out)


def _is_torch_compiling():
    from tensorrt_llm._torch.utils import is_torch_compiling

    return is_torch_compiling()


def _enable_pdl():
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return get_env_enable_pdl()


def _router_prefetch(layer) -> Optional[Tuple[int, int]]:
    """(address, bytes) of ``layer``'s MoE router weight (BF16, contiguous, a multiple of 2 KB), else None."""
    gate = getattr(getattr(layer, "mlp", None), "gate", None)
    weight = getattr(gate, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.dtype != torch.bfloat16
        or (weight.numel() * weight.element_size()) % _PF_CHUNK != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    return (weight.data_ptr(), weight.numel() * weight.element_size())


def enable_post_attention_add_rmsnorm(model: torch.nn.Module, is_plain) -> int:
    """Route the decoder layers' ``post_attention_layernorm`` (MTP layers included) through ``AddRMSNormKernel`` on
    decode rows. ``is_plain(norm)``: whether the norm runs FlashInfer's plain BF16 kernel (checked once weights are
    loaded, at the first call). Returns the number of norms routed."""
    import types

    from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3DecoderLayer

    count = 0
    for layer in model.modules():
        if not isinstance(layer, DeepseekV3DecoderLayer):
            continue
        norm = getattr(layer, "post_attention_layernorm", None)
        if norm is None or "forward" in norm.__dict__:
            continue

        def first_call(
            self,
            hidden_states,
            residual=...,
            return_norm_out=False,
            _is_plain=is_plain,
            _layer=layer,
        ):
            self._d32a_plain = bool(
                _is_plain(self)
                and self.weight.is_contiguous()
                and add_rmsnorm_matches_flashinfer(self.weight.device.index, self.weight.shape[0])
            )
            # The layer's MoE router weight, requested into L2 by this kernel (plain ints: no module state).
            self.__dict__["_la_router_prefetch"] = _router_prefetch(_layer)
            self.forward = types.MethodType(_post_norm_forward, self)
            return self.forward(hidden_states, residual, return_norm_out=return_norm_out)

        norm.forward = types.MethodType(first_call, norm)
        count += 1
    return count


__all__ += ["enable_post_attention_add_rmsnorm"]
