# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 fused BF16->FP8 (and SwiGLU->FP8) low-M GEMV/GEMM kernels with native DeepGEMM scales.

Designed for Mistral-Large-4 decode steps (M <= 64, covering B=1..16 with DSpark next_n=4):
- Reads DeepGEMM's native contiguous `[ceil(K/512), N]` int32 weight scale storage directly
  as bytes with zero extra HBM or load-time conversion.
- Multi-M-tile register blocking (`m_tiles = ceil(M / 16) <= 4`) streams FP8 weights ONCE
  from HBM and reuses every loaded weight tile across all M-tiles in registers.
- Chunks shared-memory quantization slots so SMEM never exceeds 32 KiB for any (M, K, split_k).
- Provides both `FusedFp8QuantGemvSm103` (`y = x @ W^T`) and `FusedSwiGluFp8QuantGemvSm103`
  (`y = (silu(gu[:, :K]) * gu[:, K:]) @ W^T`), eliminating separate `silu_and_mul` and
  `fp8_quantize_1x128_packed_ue8m0` launches and global activation round-trips.
"""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import mma_sync
from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)


@dsl_user_op
def _exponent(amax: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [amax.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 rcp, raw; .reg .b32 bits, mant, inc; .reg .pred p; "
            "rcp.approx.ftz.f32 rcp, 0f43e00000; mul.f32 raw, $1, rcp; "
            "mov.b32 bits, raw; and.b32 mant, bits, 0x7fffff; "
            "setp.ne.u32 p, mant, 0; selp.u32 inc, 1, 0, p; "
            "shr.u32 bits, bits, 23; add.u32 $0, bits, inc; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _float_bits(bits: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [bits.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scale_code(value: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 bits; mov.b32 bits, $1; shr.u32 $0, bits, 23; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _silu_mul_f32(gate: cutlass.Float32, up: cutlass.Float32, *, loc=None, ip=None):
    # -log2(e) = -1.4426950408889634 (0xbfb8aa3b)
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [gate.ir_value(loc=loc, ip=ip), up.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 neg_log2, ex, denom, sig, res; "
            "mul.f32 neg_log2, $1, 0fbfb8aa3b; "
            "ex2.approx.ftz.f32 ex, neg_log2; "
            "add.f32 denom, ex, 0f3f800000; "
            "rcp.approx.ftz.f32 sig, denom; "
            "mul.f32 res, $1, sig; "
            "mul.f32 $0, res, $2; }",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _load_words(address: cutlass.Int64, *, loc=None, ip=None):
    words = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _load_byte(address: cutlass.Int64, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v4_f32(addr: cutlass.Int64, *, loc=None, ip=None):
    words = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), words, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), words, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), words, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), words, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_f32x2_to_bf16x2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v2_u32(addr: cutlass.Int64, w0: cutlass.Int32, w1: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


class _FusedFp8GemvBase:
    """Shared CuTe DSL implementation for native-scale BF16->FP8 and SwiGLU->FP8 GEMV/GEMM."""

    FUSED_SWIGLU: bool = False

    def __init__(self, m: int, n: int, k: int, split_k: int, warps: int = 8, prefetch: int = 4):
        self.m = m
        self.n = n
        self.k = k
        self.split_k = split_k
        self.warps = warps
        self.tile_n = warps * 8
        self.slots = (k // 128) // split_k
        self.m_tiles = (m + 15) // 16
        self.rows = 8 if m <= 8 else self.m_tiles * 16
        self.q_slots = min(self.slots, max(1, 32768 // (self.rows * 128)))
        self.prefetch = min(prefetch, self.slots)
        self.buffers = max(self.prefetch, 1)

    def shared_chunk(self, sa, local_slot, row, chunk):
        offset = (local_slot * self.rows + row) * 32 + (chunk + row % 2 * 4) % 8 * 4
        return cute.make_tensor(
            cute.make_ptr(
                cutlass.Int32,
                (sa.iterator + offset).toint(),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((4,)),
        )

    def load_weights(self, w, ws, weights, scales, buffer, column, group, quad, kb):
        row = cute.domain_offset((column + group, kb * 32 + quad * 4), w).iterator.toint()
        low = _load_words(row)
        high = _load_words(row + 64)
        for i in range(4):
            weights[buffer, i] = low[i]
            weights[buffer, i + 4] = high[i]
        # Native DeepGEMM contiguous `[ceil(K/512), N]` int32 viewed as uint8:
        # byte offset for (nc, kb) is `(kb // 4) * (N * 4) + nc * 4 + (kb % 4)`.
        kw = kb // 4
        kb_byte = kb % 4
        kw_base = kw * (self.n * 4) + kb_byte
        for i in range(2):
            nc = column + quad * 2 + i
            sf_offset = kw_base + nc * 4
            scales[buffer, i] = _load_byte(cute.domain_offset((sf_offset,), ws).iterator.toint())

    @cute.jit
    def quantize_row_tile(self, x, sa, ss, local_slot, kb, row, chunk):
        if row < ((self.m + 3) // 4) * 4:
            values = cute.make_rmem_tensor((16,), cutlass.Float32)
            values.fill(0.0)
            if row < self.m:
                atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
                )
                src_gate = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.BFloat16,
                        cute.domain_offset((row, kb * 128 + chunk * 16), x).iterator.toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((16,)),
                )
                loaded_gate = cute.make_rmem_tensor((16,), cutlass.BFloat16)
                cute.copy(atom, src_gate, loaded_gate)
                if cutlass.const_expr(self.FUSED_SWIGLU):
                    src_up = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.BFloat16,
                            cute.domain_offset(
                                (row, self.k + kb * 128 + chunk * 16), x
                            ).iterator.toint(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((16,)),
                    )
                    loaded_up = cute.make_rmem_tensor((16,), cutlass.BFloat16)
                    cute.copy(atom, src_up, loaded_up)
                    gate_f32 = cute.make_rmem_tensor((16,), cutlass.Float32)
                    up_f32 = cute.make_rmem_tensor((16,), cutlass.Float32)
                    gate_f32.store(loaded_gate.load().to(cutlass.Float32))
                    up_f32.store(loaded_up.load().to(cutlass.Float32))
                    for i in cutlass.range_constexpr(16):
                        values[i] = _silu_mul_f32(gate_f32[i], up_f32[i])
                else:
                    values.store(loaded_gate.load().to(cutlass.Float32))
            amax = cutlass.Float32(1.0e-10)
            for i in cutlass.range_constexpr(16):
                amax = cute.arch.fmax(amax, cute.arch.fmax(values[i], -values[i]))
            for shift in cutlass.range_constexpr(3):
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            exponent = _exponent(amax)
            dequant = _float_bits(exponent << 23)
            quant = _float_bits((254 - exponent) << 23)
            packed = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)
            for i in cutlass.range_constexpr(16):
                packed[i] = (values[i] * quant).to(cutlass.Float8E4M3FN)
            cute.autovec_copy(
                cute.recast_tensor(packed, cutlass.Int32),
                self.shared_chunk(sa, local_slot, row, chunk),
            )
            if chunk == 0:
                ss[row, local_slot] = dequant
        else:
            zeros = cute.make_rmem_tensor((4,), cutlass.Int32)
            zeros.fill(0)
            cute.autovec_copy(zeros, self.shared_chunk(sa, local_slot, row, chunk))
            if chunk == 0:
                ss[row, local_slot] = cutlass.Float32(1.0)

    @cute.jit
    def _kernel_body(self, x: cute.Tensor, w: cute.Tensor, ws: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bn, sk, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        group = lane // 4
        quad = lane % 4
        slots = self.slots
        q_slots = self.q_slots
        prefetch = self.prefetch
        buffers = self.buffers
        column = bn * self.tile_n + warp * 8
        weights = cute.make_rmem_tensor((buffers, 8), cutlass.Int32)
        weight_scales = cute.make_rmem_tensor((buffers, 2), cutlass.Int32)
        for slot in cutlass.range_constexpr(prefetch):
            self.load_weights(
                w, ws, weights, weight_scales, slot, column, group, quad, sk * slots + slot
            )
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
        allocator = utils.SmemAllocator()
        sa = allocator.allocate_tensor(
            cutlass.Int32, cute.make_layout((q_slots * self.rows * 32,)), byte_alignment=16
        )
        ss = allocator.allocate_tensor(
            cutlass.Float32, cute.make_layout((self.rows, q_slots), stride=(1, self.rows))
        )
        total = cute.make_rmem_tensor((self.m_tiles, 4), cutlass.Float32)
        total.fill(0.0)
        ar = cute.make_rmem_tensor((4,), cutlass.Int32)
        ar.fill(0)
        br = cute.make_rmem_tensor((2,), cutlass.Int32)

        row_groups = self.rows // 4
        for base_slot in cutlass.range_constexpr(0, slots, q_slots):
            chunk_n = min(q_slots, slots - base_slot)
            for task in range(warp, row_groups * chunk_n, self.warps):
                local_slot = task % chunk_n
                rg = task // chunk_n
                row = rg * 4 + lane // 8
                chunk = lane % 8
                self.quantize_row_tile(
                    x, sa, ss, local_slot, sk * slots + base_slot + local_slot, row, chunk
                )
            cute.arch.sync_threads()

            for local_slot in cutlass.range_constexpr(chunk_n):
                slot = base_slot + local_slot
                kb = sk * slots + slot
                buffer = slot % buffers
                if cutlass.const_expr(prefetch == 0):
                    self.load_weights(w, ws, weights, weight_scales, 0, column, group, quad, kb)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    row0 = mt * 16 + group
                    has_hi = (self.rows > 8) if mt == 0 else True
                    low = cute.make_rmem_tensor((4,), cutlass.Int32)
                    high = cute.make_rmem_tensor((4,), cutlass.Int32)
                    cute.autovec_copy(self.shared_chunk(sa, local_slot, row0, quad), low)
                    cute.autovec_copy(self.shared_chunk(sa, local_slot, row0, quad + 4), high)
                    if cutlass.const_expr(has_hi):
                        low8 = cute.make_rmem_tensor((4,), cutlass.Int32)
                        high8 = cute.make_rmem_tensor((4,), cutlass.Int32)
                        cute.autovec_copy(self.shared_chunk(sa, local_slot, row0 + 8, quad), low8)
                        cute.autovec_copy(
                            self.shared_chunk(sa, local_slot, row0 + 8, quad + 4), high8
                        )
                    accum = cute.make_rmem_tensor((4,), cutlass.Float32)
                    accum.fill(0.0)
                    for step in cutlass.range_constexpr(4):
                        ar[0] = low[step]
                        ar[2] = high[step]
                        if cutlass.const_expr(has_hi):
                            ar[1] = low8[step]
                            ar[3] = high8[step]
                        br[0] = weights[buffer, step]
                        br[1] = weights[buffer, step + 4]
                        accum.store(
                            mma_sync(
                                cute.recast_tensor(ar, cutlass.Float8E4M3FN),
                                cute.recast_tensor(br, cutlass.Float8E4M3FN),
                                accum,
                            )
                        )
                    n_out = 4 if has_hi else 2
                    for i in cutlass.range_constexpr(n_out):
                        mr = row0 + (i // 2) * 8
                        combined_exp = (
                            _scale_code(ss[mr, local_slot]) + weight_scales[buffer, i % 2] - 254
                        )
                        half_exp = combined_exp // 2
                        scale_lo = _float_bits((half_exp + 127) << 23)
                        scale_hi = _float_bits((combined_exp - half_exp + 127) << 23)
                        total[mt, i] += (accum[i] * scale_lo) * scale_hi
                if cutlass.const_expr(prefetch > 0 and slot + prefetch < slots):
                    self.load_weights(
                        w, ws, weights, weight_scales, buffer, column, group, quad, kb + prefetch
                    )
            if cutlass.const_expr(base_slot + q_slots < slots):
                cute.arch.sync_threads()

        for mt in cutlass.range_constexpr(self.m_tiles):
            row0 = mt * 16 + group
            has_hi = (self.rows > 8) if mt == 0 else True
            n_out = 4 if has_hi else 2
            for i in cutlass.range_constexpr(n_out):
                mr = row0 + (i // 2) * 8
                nc = column + quad * 2 + i % 2
                if mr < self.m:
                    if cutlass.const_expr(self.split_k == 1):
                        y[mr, nc] = total[mt, i].to(cutlass.BFloat16)
                    else:
                        y[sk, mr, nc] = total[mt, i]

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.kernel
    def reduce(self, partial: cute.Tensor, y: cute.Tensor):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        base = (bid * 256 + tid) * 4
        total_elems = self.m * self.n
        if base + 3 < total_elems:
            p_base = partial.iterator.toint() + cutlass.Int64(base) * cutlass.Int64(4)
            slice_bytes = cutlass.Int64(total_elems) * cutlass.Int64(4)
            v0, v1, v2, v3 = _ld_v4_f32(p_base)
            for sk in cutlass.range_constexpr(self.split_k - 1):
                a0, a1, a2, a3 = _ld_v4_f32(p_base + cutlass.Int64(sk + 1) * slice_bytes)
                v0 = v0 + a0
                v1 = v1 + a1
                v2 = v2 + a2
                v3 = v3 + a3
            w0 = _pack_f32x2_to_bf16x2(v0, v1)
            w1 = _pack_f32x2_to_bf16x2(v2, v3)
            _st_v2_u32(y.iterator.toint() + cutlass.Int64(base) * cutlass.Int64(2), w0, w1)
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def single(
        self, x: cute.Tensor, w: cute.Tensor, ws: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream
    ):
        self.kernel(x, w, ws, y).launch(
            grid=(self.n // self.tile_n, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        ws: cute.Tensor,
        partial: cute.Tensor,
        y: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(x, w, ws, partial).launch(
            grid=(self.n // self.tile_n, self.split_k, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )
        self.reduce(partial, y).launch(
            grid=((self.m * self.n // 4 + 255) // 256, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


class FusedFp8QuantGemvSm103(_FusedFp8GemvBase):
    """Fused BF16->FP8 1x128 quantize + FP8 MMA with native DeepGEMM block scales."""

    FUSED_SWIGLU: bool = False

    @cute.kernel
    def kernel(self, x: cute.Tensor, w: cute.Tensor, ws: cute.Tensor, y: cute.Tensor):
        self._kernel_body(x, w, ws, y)


class FusedSwiGluFp8QuantGemvSm103(_FusedFp8GemvBase):
    """Fused SwiGLU + FP8 1x128 quantize + FP8 MMA down-projection with native DeepGEMM scales."""

    FUSED_SWIGLU: bool = True

    @cute.kernel
    def kernel(self, x: cute.Tensor, w: cute.Tensor, ws: cute.Tensor, y: cute.Tensor):
        self._kernel_body(x, w, ws, y)


FusedFp8QuantGemvSm103.kernel.set_name_prefix(
    FusedFp8QuantGemvSm103.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
FusedSwiGluFp8QuantGemvSm103.kernel.set_name_prefix(
    FusedSwiGluFp8QuantGemvSm103.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_PARTIAL_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}


def _get_partial_scratch(device_idx: int, split_k: int, m: int, n: int) -> torch.Tensor:
    needed = split_k * m * n
    stream_id = int(torch.cuda.current_stream(device_idx).cuda_stream)
    key = (device_idx, stream_id)
    buf = _PARTIAL_SCRATCH.get(key)
    if buf is None or buf.numel() < needed:
        # Allocate generous initial buffer (64 MiB -> 16M fp32) outside graph capture to avoid
        # reallocation during CUDA graph capture across layers.
        cap = max(needed, 16 * 1024 * 1024)
        buf = torch.empty((cap,), dtype=torch.float32, device=torch.device("cuda", device_idx))
        _PARTIAL_SCRATCH[key] = buf
    return buf[:needed].view(split_k, m, n)


def default_split_k(n: int, k: int, warps: int = 8) -> int:
    """Choose a split-K factor that keeps SM103 (148 SMs) saturated while dividing K // 128."""
    k_blocks = k // 128
    n_tiles = n // (warps * 8)
    # Target ~296..592 CTAs (2-4 waves across 148 SMs) without exceeding k_blocks // 2.
    target_sk = max(1, (296 + n_tiles - 1) // n_tiles)
    best = 1
    for sk in (1, 2, 3, 4, 6, 8, 12, 16):
        if sk <= k_blocks and k_blocks % sk == 0 and sk <= max(target_sk, 8):
            if sk >= target_sk:
                return sk
            best = sk
    return best


@lru_cache(maxsize=512)
def _compile(
    fused_swiglu: bool,
    m: int,
    n: int,
    k: int,
    row_stride: int,
    split_k: int,
    warps: int,
    device_idx: int,
):
    device = torch.device("cuda", device_idx)
    in_k = k * 2 if fused_swiglu else k
    x = torch.empty_strided((m, in_k), (row_stride, 1), dtype=torch.bfloat16, device=device)
    w = torch.empty((n, k // 4), dtype=torch.int32, device=device)
    k_sf_words = (k + 511) // 512
    ws = torch.empty((k_sf_words * n * 4,), dtype=torch.uint8, device=device)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    cls = FusedSwiGluFp8QuantGemvSm103 if fused_swiglu else FusedFp8QuantGemvSm103
    kernel = cls(m, n, k, split_k, warps)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    if split_k == 1:
        return cute.compile(
            kernel.single,
            *(from_dlpack(t, assumed_align=16) for t in (x, w, ws, y)),
            stream,
            options="--enable-tvm-ffi",
        )
    partial = torch.empty((split_k, m, n), dtype=torch.float32, device=device)
    return cute.compile(
        kernel,
        *(from_dlpack(t, assumed_align=16) for t in (x, w, ws, partial, y)),
        stream,
        options="--enable-tvm-ffi",
    )


def _native_ws_bytes(weight_scale: torch.Tensor) -> torch.Tensor:
    """Zero-copy uint8 view of DeepGEMM's MN-major `[N, ceil(K/512)]` int32 scale operand."""
    # DeepGEMM passes `w_s = storage.t()` where `storage` is contiguous `[ceil(K/512), N]` int32.
    # Transposing back recovers the contiguous storage with zero copy.
    storage = weight_scale.t()
    if not storage.is_contiguous():
        storage = storage.contiguous()
    return storage.view(torch.uint8).reshape(-1)


def fused_fp8_quant_gemv_sm103(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    split_k: int | None = None,
    warps: int = 8,
) -> torch.Tensor:
    """SM103 BF16->FP8 fused linear with native DeepGEMM `[N, ceil(K/512)]` int32 scales."""
    m, k = input.shape
    n = weight.shape[0]
    if split_k is None:
        split_k = default_split_k(n, k, warps)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=input.device)
    ws_u8 = _native_ws_bytes(weight_scale)
    fn = _compile(False, m, n, k, input.stride(0), split_k, warps, input.device.index)
    if split_k == 1:
        fn(input, weight.view(torch.int32), ws_u8, out)
    else:
        partial = _get_partial_scratch(input.device.index, split_k, m, n)
        fn(input, weight.view(torch.int32), ws_u8, partial, out)
    return out


def fused_swiglu_fp8_quant_gemv_sm103(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    split_k: int | None = None,
    warps: int = 8,
) -> torch.Tensor:
    """SM103 fused `silu(gu[:, :K]) * gu[:, K:]` -> FP8 -> MMA with native DeepGEMM scales."""
    m, k2 = gate_up.shape
    k = k2 // 2
    n = weight.shape[0]
    if split_k is None:
        split_k = default_split_k(n, k, warps)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=gate_up.device)
    ws_u8 = _native_ws_bytes(weight_scale)
    fn = _compile(True, m, n, k, gate_up.stride(0), split_k, warps, gate_up.device.index)
    if split_k == 1:
        fn(gate_up, weight.view(torch.int32), ws_u8, out)
    else:
        partial = _get_partial_scratch(gate_up.device.index, split_k, m, n)
        fn(gate_up, weight.view(torch.int32), ws_u8, partial, out)
    return out


def precompile_fused_fp8_gemv_sm103(
    device_idx: int,
    m_values: tuple[int, ...],
    shapes: tuple[tuple[int, int], ...] | frozenset[tuple[int, int]],
    *,
    swiglu_shapes: tuple[tuple[int, int], ...] | frozenset[tuple[int, int]] = (),
    warps: int = 8,
    streams: tuple[torch.cuda.Stream, ...] = (),
) -> None:
    """Compile fused FP8 GEMV kernels and warm per-stream scratch before CUDA graph capture."""
    with torch.cuda.device(device_idx):
        for n, k in shapes:
            sk = default_split_k(n, k, warps)
            for m in m_values:
                _compile(False, int(m), int(n), int(k), int(k), sk, warps, int(device_idx))
                if sk > 1:
                    _get_partial_scratch(device_idx, sk, m, n)
                    for st in streams:
                        with torch.cuda.stream(st):
                            _get_partial_scratch(device_idx, sk, m, n)
        for n, k in swiglu_shapes:
            sk = default_split_k(n, k, warps)
            for m in m_values:
                _compile(True, int(m), int(n), int(k), int(2 * k), sk, warps, int(device_idx))
                if sk > 1:
                    _get_partial_scratch(device_idx, sk, m, n)
                    for st in streams:
                        with torch.cuda.stream(st):
                            _get_partial_scratch(device_idx, sk, m, n)
