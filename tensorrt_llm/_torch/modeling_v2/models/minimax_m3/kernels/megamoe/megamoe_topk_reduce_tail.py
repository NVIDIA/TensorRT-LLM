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
"""The end of a MegaMoE layer whose top-k weights apply in the reduce, in one kernel.

A MegaMoE launch with ``defer_topk_reduce=True`` and ``apply_topk_in_fc1=False`` leaves one
unweighted FC2 row per (token, top-k slot) in its pre-reduced plane. The stock layer then ends
with TopkReduce (weights applied), ``shared.add_(routed)`` and the next layer's input norm. Per
token row ``t``, with scores ``s``:

    acc         = plane[t, 0] * s[t, 0]                    (FP32 mul)
    acc         = fma(plane[t, k], s[t, k], acc)           (FP32, k = 1 .. K - 1 in slot order)
    routed      = bf16(acc)
    moe         = bf16(shared[t] + routed)                 (FP32 add)

``megamoe_topk_reduce_shared_add`` stops there and writes ``moe`` into ``shared``; the caller's
norm then runs unchanged. ``megamoe_topk_reduce_add_rmsnorm`` continues as FlashInfer's CuTe DSL
``FusedAddRMSNormKernel`` does:

    h           = moe + residual[t]                        (FP32)
    residual[t] = bf16(h)
    shared[t]   = bf16(h * rsqrt(mean(h * h) + eps) * weight)

The reduce uses TopkReduce's packed FP32 multiply and fused multiply-add in its slot order, so
both forms are bit-identical to the stock kernels. The norm form is bit-identical only where
FlashInfer runs that kernel with one CTA per row (see
``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer``): the sum of squares runs FlashInfer's
``row_reduce_sum_multirow`` over that kernel's per-thread column sets, and the remaining
statements are FlashInfer's.

Given MXFP8 output buffers, the norm form also writes the normalized rows' MXFP8 form
(``mxfp8_rows.store_mxfp8_vector``), bit for bit ``trtllm::mxfp8_quantize(shared, True)``.

One CTA owns one token row; each thread loads whole 8-element vectors of every input, so the K
plane rows of a vector are in flight together. With PDL, the kernels read the plane, the scores,
the shared-expert output and the residual only after ``griddepcontrol.wait``, and release their
dependents right after it: a dependent reads the outputs only after its own wait, which returns
once this grid has completed.

Given a capture buffer, the norm form also stores the new residual ``bf16(h)`` into a column slice
of it: a speculative-decoding hidden-state capture of ``moe + residual`` in BF16 is that same value.

Given an :class:`EpochTailWait` (the launch ran the MegaMoE epoch tail, which does not wait for the
peers), one thread of every CTA also waits, after ``griddepcontrol.wait``, until every peer published
its arrival for the launch, before any thread reads the plane; a launch with no rows still runs one
CTA that only waits, since the next launch on the workspace relies on that wait.

Given ``fenceless=True`` (the plane holds a fenceless-combine launch's words, see
``megamoe_fenceless_combine``), each thread polls its plane vectors before the wait instead,
decodes them into the same registers after it and clears them; everything else is unchanged.
"""

import dataclasses
import functools
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import spin_wait

from .fork.cutedsl_megamoe.helpers.kernel_stamps import read_globaltimer
from .fork.cutedsl_megamoe.helpers.ptx_helpers import exit as cta_exit
from .fork.cutedsl_megamoe.helpers.ptx_helpers import (
    ld_relaxed_sys_v2_b64,
    nanosleep,
    st_relaxed_sys_v2_b64,
)
from .fork.megamoe_fenceless_combine import (
    COMBINE_POLL_BOUND_NS,
    COMBINE_POLL_SLEEP_NS,
    COMBINE_WORD_XOR,
)
from .mxfp8_rows import (
    check_mxfp8_rows,
    mxfp8_fakes,
    rcp_approx_ftz,
    store_mxfp8_vector,
    zero_mxfp8_pad_rows,
)

_VEC = 8  # BF16 elements per 16-byte vector
# Above this many rows the shared-add form caps its CTA at _PREFILL_MAX_THREADS threads: with one H / 8-thread CTA
# per row, too few CTAs stay resident per SM to keep the plane loads in flight (H = 6144, K = 4: 46 us vs 63 us
# at 8192 rows; up to 1024 rows the geometry is unchanged).
_PREFILL_MIN_ROWS = 1025
_PREFILL_MAX_THREADS = 384


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


def _num_threads(hidden_size: int, min_threads: int, max_threads: int = 1024) -> int:
    """The largest CTA (at most ``max_threads`` threads, whole warps) giving each thread whole vectors."""
    num_vectors = hidden_size // _VEC
    for warps in range(max_threads // 32, 0, -1):
        threads = warps * 32
        if num_vectors % threads == 0 and threads >= min_threads:
            return threads
    return 0


@dataclasses.dataclass(frozen=True)
class EpochTailWait:
    """What the reduce of a MegaMoE epoch-tail launch waits on (``megamoe_epoch_tail_words``).

    ``parity`` is the int32 ``[1]`` launch parity word, which the launch flipped before it completed;
    ``arrivals`` the int32 ``[2]`` arrival counters, one per parity, at which every one of the
    ``world_size`` ranks (this one included) adds one per launch.
    """

    parity: torch.Tensor
    arrivals: torch.Tensor
    world_size: int

    def __post_init__(self) -> None:
        for name, tensor, numel in (("parity", self.parity, 1), ("arrivals", self.arrivals, 2)):
            if tensor.dtype != torch.int32 or tensor.numel() != numel or not tensor.is_contiguous():
                raise ValueError(f"{name} must be a contiguous int32 tensor of {numel}")
        if self.arrivals.data_ptr() % 8 != 0 or self.world_size < 2:
            raise ValueError("arrivals must be 8-byte aligned and world_size at least 2")


class _TopkReduceSharedAdd:
    """Weighted top-k reduce of the plane plus the shared-expert output, per 8-element vector.

    ``arrival_target`` (> 0) compiles the epoch tail's arrival wait (``_wait_arrivals``) in; ``fenceless`` the
    fenceless-combine poll before the waits (``_poll_plane``) and the decode after them (``_settle_plane``).
    """

    def __init__(
        self,
        hidden_size: int,
        num_topk: int,
        num_threads: int,
        arrival_target: int = 0,
        fenceless: bool = False,
    ):
        num_vectors = hidden_size // _VEC
        if hidden_size % _VEC != 0 or num_threads % 32 != 0 or num_vectors % num_threads != 0:
            raise ValueError(
                f"{num_threads} threads do not tile the {num_vectors} vectors of a "
                f"{hidden_size}-wide row"
            )
        if num_topk <= 0:
            raise ValueError(f"num_topk must be positive, got {num_topk}")
        self.H = hidden_size
        self.num_topk = num_topk
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads
        self.arrival_target = int(arrival_target)
        self.fenceless = fenceless

    @cute.jit
    def _wait_arrivals(self, mParity: cute.Tensor, mArrivals: cute.Tensor, tidx) -> None:
        """Epoch tail: thread 0 waits until the launch's arrival counter holds every rank's arrival (acquire,
        system scope), then the CTA barrier orders that before every thread's plane load. The MegaMoE launch
        flipped the parity word before it completed, so the launch's counter is the other one."""
        if tidx == Int32(0):
            launch_parity = (mParity[0] & Int32(1)) ^ Int32(1)
            spin_wait(
                mArrivals.iterator + launch_parity,
                lambda value: value == Int32(self.arrival_target),
                scope="sys",
            )
        cute.arch.barrier()

    @cute.jit
    def _poll_plane(self, mPlane, mScores, row, tidx, words):
        """Fenceless combine, before the wait: load this thread's plane vectors as words and reload the zero ones until
        none is left or the poll bound passes, then clear every vector whose two words arrived (each word is written
        once a launch, so its value is final; the next launch's words follow this grid). A route whose score reads
        zero here is left for after the wait (the read is only a hint: :meth:`_settle_plane` reloads and clears every
        vector with a word still zero once the launch is complete)."""
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        hint = cute.make_rmem_tensor((num_topk,), Float32)
        cute.autovec_copy(mScores[row, None], hint)
        base = Int64(mPlane.iterator.toint())
        row_base = Int64(row) * Int64(num_topk * self.H)
        missing = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            for k in cutlass.range_constexpr(num_topk):
                words[0, k, i] = Int64(0)
                words[1, k, i] = Int64(0)
                if hint[k] != Float32(0.0):
                    address = base + (
                        row_base + Int64(k * self.H) + Int64(v) * Int64(_VEC)
                    ) * Int64(2)
                    words[0, k, i], words[1, k, i] = ld_relaxed_sys_v2_b64(address)
                    missing = missing | (words[0, k, i] == Int64(0)) | (words[1, k, i] == Int64(0))
        start = read_globaltimer()
        while missing:
            nanosleep(COMBINE_POLL_SLEEP_NS)
            missing = cutlass.Boolean(False)
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                for k in cutlass.range_constexpr(num_topk):
                    if hint[k] != Float32(0.0):
                        if (words[0, k, i] == Int64(0)) | (words[1, k, i] == Int64(0)):
                            address = base + (
                                row_base + Int64(k * self.H) + Int64(v) * Int64(_VEC)
                            ) * Int64(2)
                            words[0, k, i], words[1, k, i] = ld_relaxed_sys_v2_b64(address)
                            missing = (
                                missing
                                | (words[0, k, i] == Int64(0))
                                | (words[1, k, i] == Int64(0))
                            )
            if read_globaltimer() - start > Int64(COMBINE_POLL_BOUND_NS):
                missing = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            for k in cutlass.range_constexpr(num_topk):
                if (words[0, k, i] != Int64(0)) & (words[1, k, i] != Int64(0)):
                    address = base + (
                        row_base + Int64(k * self.H) + Int64(v) * Int64(_VEC)
                    ) * Int64(2)
                    st_relaxed_sys_v2_b64(address, Int64(0), Int64(0))

    @cute.jit
    def _settle_plane(self, mPlane, row, tidx, words, terms):
        """Fenceless combine, after the wait (every word is final): reload and clear the vectors with a word still zero
        (the others were cleared before the wait), and decode every vector into ``terms``."""
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        word_xor = Int64(COMBINE_WORD_XOR)
        base = Int64(mPlane.iterator.toint())
        row_base = Int64(row) * Int64(num_topk * self.H)
        terms_words = cute.recast_tensor(terms, cutlass.Int64)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            for k in cutlass.range_constexpr(num_topk):
                address = base + (row_base + Int64(k * self.H) + Int64(v) * Int64(_VEC)) * Int64(2)
                if (words[0, k, i] == Int64(0)) | (words[1, k, i] == Int64(0)):
                    words[0, k, i], words[1, k, i] = ld_relaxed_sys_v2_b64(address)
                    st_relaxed_sys_v2_b64(address, Int64(0), Int64(0))
                terms_words[0, k, i] = words[0, k, i] ^ word_xor
                terms_words[1, k, i] = words[1, k, i] ^ word_xor

    @cute.jit
    def _load_row(self, mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec):
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))
        gPlane = cute.zipped_divide(mPlane[row, None, None], (num_topk, _VEC))
        cute.autovec_copy(mScores[row, None], score_reg)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            if cutlass.const_expr(not self.fenceless):
                plane_vec = gPlane[(None, None), (0, v)]
                for k in cutlass.range_constexpr(num_topk):
                    cute.copy(bf16_atom, _aligned(plane_vec[k, None], vec_bytes), terms[None, k, i])
            cute.copy(bf16_atom, _aligned(gShared[(None,), v], vec_bytes), shared_vec[None, i])

    @cute.jit
    def _reduce_add(self, terms, score_reg, shared_vec, i: cutlass.Constexpr[int], moe):
        num_topk: cutlass.Constexpr[int] = self.num_topk
        # TopkReduce: FP32 slot-order mul / fma with the top-k score, rounded to BF16.
        acc = cute.make_rmem_tensor((_VEC,), Float32)
        for k in cutlass.range_constexpr(num_topk):
            score_pair = (Float32(score_reg[k]), Float32(score_reg[k]))
            for j in cutlass.range_constexpr(0, _VEC, 2):
                value_pair = (Float32(terms[j, k, i]), Float32(terms[j + 1, k, i]))
                if cutlass.const_expr(k == 0):
                    acc[j], acc[j + 1] = cute.arch.mul_packed_f32x2(value_pair, score_pair)
                else:
                    acc[j], acc[j + 1] = cute.arch.fma_packed_f32x2(
                        value_pair, score_pair, (acc[j], acc[j + 1])
                    )
        routed = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        routed.store(acc.load().to(cutlass.BFloat16))
        # shared + routed in FP32, rounded to BF16 (PyTorch's BF16 add).
        moe_f32 = cute.make_rmem_tensor((_VEC,), Float32)
        for j in cutlass.range_constexpr(_VEC):
            moe_f32[j] = Float32(shared_vec[j, i]) + Float32(routed[j])
        moe.store(moe_f32.load().to(cutlass.BFloat16))


class TopkReduceSharedAddKernel(_TopkReduceSharedAdd):
    """Weighted top-k reduce plus the shared-expert output, written into the shared rows.

    Args:
        hidden_size: Row length H.
        num_topk: Top-k slots K per token in the plane.
        num_threads: Threads per CTA; H / 8 must be a multiple of it.
    """

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        M: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mPlane, mScores, mShared, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        enable_pdl: cutlass.Constexpr[bool],
        mParity: Optional[cute.Tensor] = None,
        mArrivals: Optional[cute.Tensor] = None,
        num_rows: Optional[Int32] = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))

        terms = cute.make_rmem_tensor((_VEC, num_topk, vectors_per_thread), cutlass.BFloat16)
        words = cute.make_rmem_tensor((2, num_topk, vectors_per_thread), cutlass.Int64)
        if cutlass.const_expr(self.fenceless):
            self._poll_plane(mPlane, mScores, row, tidx, words)

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.arrival_target > 0):
            self._wait_arrivals(mParity, mArrivals, tidx)
            # A launch with no rows runs one CTA that only waits.
            if row >= num_rows:
                cta_exit()

        if cutlass.const_expr(self.fenceless):
            self._settle_plane(mPlane, row, tidx, words, terms)
        score_reg = cute.make_rmem_tensor((num_topk,), Float32)
        shared_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        self._load_row(mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec)

        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            moe = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            self._reduce_add(terms, score_reg, shared_vec, i, moe)
            cute.copy(bf16_atom, moe, _aligned(gShared[(None,), v], vec_bytes))


class TopkReduceSharedAddAfterArrivalsKernel(TopkReduceSharedAddKernel):
    """:class:`TopkReduceSharedAddKernel` with the epoch tail's arrival wait (``arrival_target`` > 0): its launcher
    also takes the parity word, the arrival counters and the live row count, ``M`` CTAs at least one."""

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        M: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
        mParity: cute.Tensor,
        mArrivals: cute.Tensor,
        num_rows: Int32,
    ):
        self.kernel(mPlane, mScores, mShared, enable_pdl, mParity, mArrivals, num_rows).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )


class TopkReduceAddRMSNormKernel(_TopkReduceSharedAdd):
    """Weighted top-k reduce, shared add and residual add + RMSNorm of BF16 token rows.

    Args:
        hidden_size: Row length H.
        num_topk: Top-k slots K per token in the plane.
        num_threads: Threads per CTA; H / 8 must be a multiple of it.
        emit_mxfp8: Also write the normalized rows' MXFP8 form into the q / sf arguments (H a multiple of 128);
            without it the kernel never touches them.
        capture: Also store the new residual rows into the capture argument at its column offset (in vectors).
    """

    def __init__(
        self,
        hidden_size: int,
        num_topk: int,
        num_threads: int,
        emit_mxfp8: bool = False,
        capture: bool = False,
        arrival_target: int = 0,
        fenceless: bool = False,
    ):
        from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
        from flashinfer.norm.utils import row_reduce_sum_multirow

        super().__init__(hidden_size, num_topk, num_threads, arrival_target, fenceless)
        if emit_mxfp8 and hidden_size % 128 != 0:
            raise ValueError(
                f"MXFP8 rows need a hidden size that is a multiple of 128, got {hidden_size}"
            )
        self.emit_mxfp8 = emit_mxfp8
        self.capture = capture
        self._row_reduce_sum_multirow = row_reduce_sum_multirow
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
        if reference.cluster_n != 1 or reference.vec_size != _VEC:
            raise ValueError(
                f"hidden size {hidden_size} does not map to one CTA per row with 8-element "
                "vectors in FusedAddRMSNormKernel"
            )
        if reference.threads_per_row > num_threads:
            raise ValueError("the row reduction needs more threads than the CTA has")
        if reference.threads_per_row * reference.num_vec_blocks * _VEC != hidden_size:
            raise ValueError("FusedAddRMSNormKernel does not cover the row exactly")
        self.weight_bias = reference.weight_bias
        # FlashInfer's per-thread geometry for this H: thread t of the row holds the vectors
        # t, t + threads_per_row, ... (num_vec_blocks of them).
        self.ref_threads_per_row = reference.threads_per_row
        self.ref_warps_per_row = reference.warps_per_row
        self.ref_vec_blocks = reference.num_vec_blocks

    def _smem_size_in_bytes(self) -> int:
        return self.H * 4 + self.ref_warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mCapture: cute.Tensor,
        capture_vec: Int32,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            mCapture,
            capture_vec,
            Int32(M),
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mCapture: cute.Tensor,
        capture_vec: Int32,
        num_rows: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        mParity: Optional[cute.Tensor] = None,
        mArrivals: Optional[cute.Tensor] = None,
    ):
        row_reduce_sum_multirow = self._row_reduce_sum_multirow
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        H = self.H
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        weight_bias = self.weight_bias
        capture: cutlass.Constexpr[bool] = self.capture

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
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))
        gResidual = cute.zipped_divide(mResidual[row, None], (_VEC,))

        # The norm weight is a parameter, written before any forward: load it before the wait.
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        terms = cute.make_rmem_tensor((_VEC, num_topk, vectors_per_thread), cutlass.BFloat16)
        words = cute.make_rmem_tensor((2, num_topk, vectors_per_thread), cutlass.Int64)
        if cutlass.const_expr(self.fenceless):
            self._poll_plane(mPlane, mScores, row, tidx, words)

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.arrival_target > 0):
            self._wait_arrivals(mParity, mArrivals, tidx)

        if cutlass.const_expr(self.fenceless):
            self._settle_plane(mPlane, row, tidx, words, terms)
        score_reg = cute.make_rmem_tensor((num_topk,), Float32)
        shared_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        self._load_row(mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec)
        residual_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gResidual[(None,), v], vec_bytes), residual_vec[None, i])

        h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
        if cutlass.const_expr(capture):
            gCapture = cute.zipped_divide(mCapture[row, None], (_VEC,))
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            moe = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            self._reduce_add(terms, score_reg, shared_vec, i, moe)
            # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
            h = moe.load().to(Float32) + residual_vec[None, i].load().to(Float32)
            h_vec[None, i].store(h)
            residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            residual_out.store(h.to(cutlass.BFloat16))
            cute.copy(bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes))
            if cutlass.const_expr(capture):
                cute.copy(
                    bf16_atom,
                    residual_out,
                    _aligned(gCapture[(None,), v + capture_vec], vec_bytes),
                )
            cute.autovec_copy(h_vec[None, i], vH[(None,), v])

        cute.arch.barrier()

        # Sum of squares as FusedAddRMSNormKernel computes it: thread t of the first
        # ref_threads_per_row threads holds FlashInfer thread t's columns, vector blocks in order.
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
            cute.arch.barrier()

        cute.arch.barrier()
        rstd = sRstd[0]

        emit_mxfp8: cutlass.Constexpr[bool] = self.emit_mxfp8
        num_k_tiles: cutlass.Constexpr[int] = (H // 32 + 3) // 4
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            w = w_vec[None, i].load().to(Float32)
            y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
            out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            cute.copy(bf16_atom, out, _aligned(gShared[(None,), v], vec_bytes))
            if cutlass.const_expr(emit_mxfp8):
                store_mxfp8_vector(
                    out, mQ, mSF, row, v, num_k_tiles, rcp_approx_ftz(Float32(448.0))
                )

        if cutlass.const_expr(emit_mxfp8):
            zero_mxfp8_pad_rows(mSF, row, num_rows, tidx, num_threads, num_k_tiles)


class TopkReduceAddRMSNormAfterArrivalsKernel(TopkReduceAddRMSNormKernel):
    """:class:`TopkReduceAddRMSNormKernel` with the epoch tail's arrival wait (``arrival_target`` > 0): its launcher
    also takes the parity word and the arrival counters."""

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mCapture: cute.Tensor,
        capture_vec: Int32,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
        mParity: cute.Tensor,
        mArrivals: cute.Tensor,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            mCapture,
            capture_vec,
            Int32(M),
            eps,
            enable_pdl,
            mParity,
            mArrivals,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )


def megamoe_topk_reduce_add_rmsnorm_matches_flashinfer(
    device: torch.device, hidden_size: int
) -> bool:
    """Whether ``flashinfer.norm.fused_add_rmsnorm`` runs the kernel the norm form copies.

    FlashInfer's CUDA JIT norm and the cluster variant of ``FusedAddRMSNormKernel`` (very large
    hidden sizes) are not covered, nor is a FlashInfer without that kernel.
    """
    try:
        import flashinfer.norm
        from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
        from flashinfer.norm.utils import row_reduce_sum_multirow  # noqa: F401
    except ImportError:
        return False
    use_cuda_norm = getattr(flashinfer.norm, "_use_cuda_norm", None)
    if use_cuda_norm is None or use_cuda_norm(device) or hidden_size % _VEC != 0:
        return False
    with torch.cuda.device(device):
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    return (
        reference.cluster_n == 1
        and reference.vec_size == _VEC
        and reference.threads_per_row * reference.num_vec_blocks * _VEC == hidden_size
        and _num_threads(hidden_size, reference.threads_per_row) > 0
    )


def _fake_inputs(hidden_size: int, num_topk: int):
    sym_m = cute.sym_int(64)
    plane = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, num_topk, hidden_size), stride_order=(2, 1, 0), assumed_align=16
    )
    scores = cute.runtime.make_fake_compact_tensor(
        Float32, (sym_m, num_topk), stride_order=(1, 0), assumed_align=4
    )
    rows = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    return sym_m, plane, scores, rows


def _fake_epoch_words():
    """The parity word and the arrival counters of an epoch-tail launch (``EpochTailWait``)."""
    parity = cute.runtime.make_fake_compact_tensor(Int32, (1,), assumed_align=4)
    arrivals = cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=8)
    return parity, arrivals


@functools.cache
def _compile_topk_reduce_shared_add(
    hidden_size: int,
    num_topk: int,
    enable_pdl: bool,
    max_threads: int = 1024,
    arrival_target: int = 0,
    fenceless: bool = False,
):
    num_threads = _num_threads(hidden_size, 32, max_threads)
    if num_threads == 0:
        raise ValueError(f"hidden size {hidden_size} does not tile into 8-element vectors")
    kernel_cls = (
        TopkReduceSharedAddAfterArrivalsKernel if arrival_target > 0 else TopkReduceSharedAddKernel
    )
    kernel_obj = kernel_cls(hidden_size, num_topk, num_threads, arrival_target, fenceless)
    _, plane_fake, scores_fake, shared_fake = _fake_inputs(hidden_size, num_topk)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    epoch_fakes = (*_fake_epoch_words(), Int32(1)) if arrival_target > 0 else ()
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        Int64(1),
        enable_pdl,
        stream_fake,
        *epoch_fakes,
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_topk_reduce_add_rmsnorm(
    hidden_size: int,
    num_topk: int,
    enable_pdl: bool,
    emit_mxfp8: bool = False,
    capture: bool = False,
    arrival_target: int = 0,
    fenceless: bool = False,
):
    from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel

    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    num_threads = _num_threads(hidden_size, reference.threads_per_row)
    kernel_cls = (
        TopkReduceAddRMSNormAfterArrivalsKernel
        if arrival_target > 0
        else TopkReduceAddRMSNormKernel
    )
    kernel_obj = kernel_cls(
        hidden_size, num_topk, num_threads, emit_mxfp8, capture, arrival_target, fenceless
    )
    sym_m, plane_fake, scores_fake, shared_fake = _fake_inputs(hidden_size, num_topk)
    residual_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    # Own row count: without the epilogue the kernel takes a one-row placeholder.
    q_fake, sf_fake = mxfp8_fakes(hidden_size, cute.sym_int())
    # Own shape: without the capture option the kernel takes a one-row placeholder.
    capture_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    # Same compile options as FlashInfer's norm kernels.
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        residual_fake,
        w_fake,
        q_fake,
        sf_fake,
        capture_fake,
        Int32(0),
        Int64(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        *(_fake_epoch_words() if arrival_target > 0 else ()),
        options="--enable-tvm-ffi",
    )


def _check_rows(plane: torch.Tensor, scores: torch.Tensor, shared: torch.Tensor) -> None:
    if plane.dim() != 3 or scores.dim() != 2 or shared.dim() != 2:
        raise ValueError("plane is [M, K, H], scores [M, K] and shared [M, H]")
    num_rows, num_topk, hidden_size = plane.shape
    if tuple(scores.shape) != (num_rows, num_topk) or tuple(shared.shape) != (
        num_rows,
        hidden_size,
    ):
        raise ValueError(
            f"shapes disagree: plane {tuple(plane.shape)}, scores {tuple(scores.shape)}, "
            f"shared {tuple(shared.shape)}"
        )
    if plane.dtype != torch.bfloat16 or shared.dtype != torch.bfloat16:
        raise ValueError("plane and shared must be BF16")
    if scores.dtype != torch.float32:
        raise ValueError("scores must be FP32")
    for name, tensor in (("plane", plane), ("scores", scores), ("shared", shared)):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if plane.data_ptr() % 16 != 0 or shared.data_ptr() % 16 != 0:
        raise ValueError("plane and shared must be 16-byte aligned")


def megamoe_topk_reduce_shared_add(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    *,
    enable_pdl: bool,
    epoch: Optional[EpochTailWait] = None,
    fenceless: bool = False,
) -> None:
    """Weighted top-k reduce of the plane plus the shared-expert output, into ``shared``.

    Same values as ``shared.add_(TopkReduce(plane, scores))`` with the BF16 combine format.

    Args:
        plane: Pre-reduced plane [M, K, H], BF16, contiguous: one unweighted FC2 row per
            (token, top-k slot).
        scores: Top-k scores [M, K], FP32, contiguous, in the plane's slot order.
        shared: Shared-expert output [M, H], BF16, contiguous. Receives the sum.
        enable_pdl: Launch with programmatic dependent launch.
        epoch: The launch ran the MegaMoE epoch tail: wait for every rank's arrival before reading the
            plane (with no rows, launch one CTA that only waits).
        fenceless: The plane holds a fenceless-combine launch's words (``megamoe_fenceless_combine``): poll them
            before the wait, decode them and clear them. Same results.
    """
    _check_rows(plane, scores, shared)
    num_rows, num_topk, hidden_size = plane.shape
    if epoch is not None:
        _reduce_shared_add_after_arrivals(plane, scores, shared, enable_pdl, epoch, fenceless)
        return
    if num_rows == 0:
        return
    max_threads = _PREFILL_MAX_THREADS if num_rows >= _PREFILL_MIN_ROWS else 1024
    kernel = _compile_topk_reduce_shared_add(
        hidden_size, num_topk, enable_pdl, max_threads, fenceless=bool(fenceless)
    )
    kernel(plane, scores, shared, num_rows)


def _reduce_shared_add_after_arrivals(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    enable_pdl: bool,
    epoch: EpochTailWait,
    fenceless: bool = False,
) -> None:
    """The shared-add form with the epoch tail's arrival wait; with no rows, one CTA that only waits (it polls no
    combine words: its placeholder plane holds none)."""
    num_rows, num_topk, hidden_size = plane.shape
    if num_rows == 0:
        plane, scores, shared = _no_reduce_rows(num_topk, hidden_size, shared.device)
        fenceless = False
    max_threads = _PREFILL_MAX_THREADS if num_rows >= _PREFILL_MIN_ROWS else 1024
    kernel = _compile_topk_reduce_shared_add(
        hidden_size, num_topk, enable_pdl, max_threads, epoch.world_size, bool(fenceless)
    )
    kernel(plane, scores, shared, max(num_rows, 1), epoch.parity, epoch.arrivals, num_rows)


def megamoe_topk_reduce_add_rmsnorm(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
    q: Optional[torch.Tensor] = None,
    sf: Optional[torch.Tensor] = None,
    capture: Optional[Tuple[torch.Tensor, int]] = None,
    epoch: Optional[EpochTailWait] = None,
    fenceless: bool = False,
) -> None:
    """Weighted top-k reduce, shared add, residual add and RMSNorm, in place.

    Same values as ``shared.add_(TopkReduce(plane, scores))`` followed by
    ``flashinfer.norm.fused_add_rmsnorm(shared, residual, weight, eps)`` where
    ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds; given ``q`` and ``sf``, also
    ``trtllm::mxfp8_quantize(shared, True)`` of the normalized rows.

    Args:
        plane: Pre-reduced plane [M, K, H], BF16, contiguous: one unweighted FC2 row per
            (token, top-k slot).
        scores: Top-k scores [M, K], FP32, contiguous, in the plane's slot order.
        shared: Shared-expert output [M, H], BF16, contiguous. Receives the normalized rows.
        residual: Residual [M, H], BF16, contiguous. Receives the new residual.
        weight: RMSNorm weight [H], BF16, contiguous.
        eps: RMSNorm epsilon.
        enable_pdl: Launch with programmatic dependent launch.
        q: E4M3 [M, H], contiguous, or None. Receives the normalized rows' MXFP8 form.
        sf: UINT8, at least ``mxfp8_rows.scale_bytes(M, H)``, given with ``q``. Receives the
            swizzled UE8M0 scales.
        capture: (buffer, column): also store the new residual rows into ``buffer[:M, column:column + H]``;
            ``buffer`` is BF16 [>= M, W], contiguous and 16-byte aligned, with W and ``column`` multiples
            of 8.
        epoch: The launch ran the MegaMoE epoch tail: wait for every rank's arrival before reading the
            plane (with no rows, launch one CTA that only waits).
        fenceless: The plane holds a fenceless-combine launch's words (see ``megamoe_topk_reduce_shared_add``).
    """
    if (q is None) != (sf is None):
        raise ValueError("q and sf go together")
    _check_rows(plane, scores, shared)
    num_rows, num_topk, hidden_size = plane.shape
    if tuple(residual.shape) != tuple(shared.shape) or tuple(weight.shape) != (hidden_size,):
        raise ValueError(
            f"residual {tuple(residual.shape)} and weight {tuple(weight.shape)} do not match "
            f"shared {tuple(shared.shape)}"
        )
    if residual.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("residual and weight must be BF16")
    if not residual.is_contiguous() or not weight.is_contiguous():
        raise ValueError("residual and weight must be contiguous")
    if residual.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
        raise ValueError("residual and weight must be 16-byte aligned")
    if q is not None:
        check_mxfp8_rows(q, sf, num_rows, hidden_size)
    if num_rows == 0:
        if epoch is not None:
            _reduce_shared_add_after_arrivals(plane, scores, shared, enable_pdl, epoch)
        return
    capture_rows, capture_vec = _capture_args(capture, num_rows, hidden_size, shared.device)
    emit_mxfp8 = q is not None
    if emit_mxfp8:
        q_words = q.view(torch.int64)
    else:
        q_words, sf = _no_mxfp8_rows(hidden_size, shared.device)
    kernel = _compile_topk_reduce_add_rmsnorm(
        hidden_size,
        num_topk,
        enable_pdl,
        emit_mxfp8,
        capture is not None,
        0 if epoch is None else epoch.world_size,
        bool(fenceless),
    )
    kernel(
        plane,
        scores,
        shared,
        residual,
        weight,
        q_words,
        sf,
        capture_rows,
        capture_vec,
        num_rows,
        eps,
        *(() if epoch is None else (epoch.parity, epoch.arrivals)),
    )


def _capture_args(capture, num_rows: int, hidden_size: int, device: torch.device):
    """The capture buffer and its column offset in 8-element vectors, or a placeholder and 0."""
    if capture is None:
        return _no_capture_rows(device), 0
    buffer, column = capture
    if (
        buffer.dtype != torch.bfloat16
        or buffer.dim() != 2
        or not buffer.is_contiguous()
        or buffer.data_ptr() % 16 != 0
        or buffer.shape[0] < num_rows
        or buffer.shape[1] % _VEC != 0
        or column % _VEC != 0
        or not 0 <= column <= buffer.shape[1] - hidden_size
    ):
        raise ValueError(
            f"capture buffer {tuple(buffer.shape)} {buffer.dtype} at column {column} does not take "
            f"{num_rows} rows of {hidden_size}"
        )
    return buffer, column // _VEC


@functools.cache
def _no_capture_rows(device: torch.device) -> torch.Tensor:
    """The one-row placeholder for the capture argument of a kernel compiled without it."""
    return torch.empty((1, _VEC), dtype=torch.bfloat16, device=device)


@functools.cache
def _no_reduce_rows(num_topk: int, hidden_size: int, device: torch.device):
    """One-row placeholders for the shared-add form's wait-only launch (no rows to reduce)."""
    return (
        torch.empty((1, num_topk, hidden_size), dtype=torch.bfloat16, device=device),
        torch.empty((1, num_topk), dtype=torch.float32, device=device),
        torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device),
    )


@functools.cache
def _no_mxfp8_rows(hidden_size: int, device: torch.device):
    """One-row placeholders for the MXFP8 arguments of a kernel compiled without the epilogue."""
    return (
        torch.empty((1, hidden_size // 8), dtype=torch.int64, device=device),
        torch.empty(16, dtype=torch.uint8, device=device),
    )


__all__ = [
    "EpochTailWait",
    "TopkReduceAddRMSNormAfterArrivalsKernel",
    "TopkReduceAddRMSNormKernel",
    "TopkReduceSharedAddAfterArrivalsKernel",
    "TopkReduceSharedAddKernel",
    "megamoe_topk_reduce_add_rmsnorm",
    "megamoe_topk_reduce_add_rmsnorm_matches_flashinfer",
    "megamoe_topk_reduce_shared_add",
]
