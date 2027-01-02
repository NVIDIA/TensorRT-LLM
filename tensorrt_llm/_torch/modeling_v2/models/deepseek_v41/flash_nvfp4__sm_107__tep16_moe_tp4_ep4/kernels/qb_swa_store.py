# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tep16 Reuse layer's Q-B and its SWA cache write in one launch (SM107, decode steps of the low-M Q-B): the Q-B
GEMM's own CTAs, then a warp per SWA row with ``QuantizeScatterKernel``'s operations in its order (the same bits)."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr

from tensorrt_llm._torch.kernels.blackwell.lowm_fp8_mma_gemm import (
    N_TILE,
    ROPE_DIM,
    LowMFp8MmaGemmKernel,
)
from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm.math_utils import ceil_div

HEAD_DIM = 512  # kv channels of a SWA row
SWA_ROW = 528  # bytes per SWA row: 512 E4M3 + 16 UE8M0 scales
MAX_ROWS = 64  # the low-M Q-B kernel's rows (`LowMFp8MmaGemmKernel`: <= 64); the target's own row rule gates


def _numerics():
    """``QuantizeScatterKernel``'s numerics (CSA2's cache-kernel namespace; built once, cached by its module)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import _cache_kernels

    return _cache_kernels()


class QbSwaStoreKernel(LowMFp8MmaGemmKernel):
    """``LowMFp8MmaGemmKernel`` (plain or folded-norm Q-B, no split / pack / SwiGLU / groups) plus ``swa_rows`` SWA
    row writes in the same grid."""

    def __init__(self, *, n_extent: int, swa_rows: int, swa_eps: float, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.split_n or self.index_pack or self.out_swiglu or self.group_n or self.rope_head_dim:
            raise ValueError("the fused SWA write takes a plain (or folded-norm) Q-B launch")
        if not 1 <= swa_rows <= MAX_ROWS:
            raise ValueError(f"swa_rows={swa_rows} must be in [1, {MAX_ROWS}]")
        if n_extent % (N_TILE * self.n_tiles):
            raise ValueError(f"N={n_extent} must be a multiple of {N_TILE * self.n_tiles}")
        self.gemm_ctas = n_extent // (N_TILE * self.n_tiles)
        self.swa_rows = swa_rows
        self.swa_ctas = ceil_div(swa_rows, self.k_warps)
        self.swa_eps = float(swa_eps)
        # (no namespace or object attributes: the DSL flattens the kernel object's attributes when it traces)

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gS: cute.Tensor,
        gC: cute.Tensor,
        gC2: cute.Tensor,
        gPos: cute.Tensor,
        gCosSin: cute.Tensor,
        gGamma: cute.Tensor,
        gKv: cute.Tensor,
        gKvGamma: cute.Tensor,
        gSlots: cute.Tensor,
        gPool: cute.Tensor,
        gSwaPos: cute.Tensor,
        gSwaCs: cute.Tensor,
        stream,
    ) -> None:
        copy_a = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            Uint8,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.fused_kernel(
            gA, gB, gS, gC, gC2, gPos, gCosSin, gGamma, gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, copy_a, copy_b
        ).launch(
            grid=[self.gemm_ctas + self.swa_ctas, 1, 1],
            block=[32 * self.k_warps, 1, 1],
            smem=self.k_warps * self.row_tiles * 16 * (N_TILE * self.n_tiles + 1) * 4
            + 16
            + (self.row_tiles * 16 * 2 * (ROPE_DIM // 2) * 4 + 16 if self.a_rope_smem else 0),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )  # fmt: skip

    @cute.kernel
    def fused_kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gS: cute.Tensor,
        gC: cute.Tensor,
        gC2: cute.Tensor,
        gPos: cute.Tensor,
        gCosSin: cute.Tensor,
        gGamma: cute.Tensor,
        gKv: cute.Tensor,
        gKvGamma: cute.Tensor,
        gSlots: cute.Tensor,
        gPool: cute.Tensor,
        gSwaPos: cute.Tensor,
        gSwaCs: cute.Tensor,
        copy_a: cute.CopyAtom,
        copy_b: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < self.gemm_ctas:
            self._gemm_cta(gA, gB, gS, gC, gC2, gPos, gCosSin, gGamma, copy_a, copy_b, tidx, bidx)
        else:
            self._swa_cta(
                gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, tidx, bidx - self.gemm_ctas
            )

    @cute.jit
    def _swa_cta(self, gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, tidx, cta) -> None:
        """Rows ``k_warps * cta + warp``: a warp per row, after the dependency wait (the rows are q_a | kv's output)."""
        if const_expr(self.use_pdl and self.release_after_wait):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()
        elif const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
            griddepcontrol_wait()
        warp = tidx // 32
        lane = tidx % 32
        row = cta * self.k_warps + warp
        if row < self.swa_rows:
            self._swa_row(gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, row, lane)

    @cute.jit
    def _swa_row(self, gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, row, lane) -> None:
        """Row ``row``'s SWA bytes as ``QuantizeScatterKernel`` stores them, the same operations in the same order:
        RMSNorm, interleaved RoPE of the last 64 channels, E4M3 with UE8M0 scales per 32, stored at the row's slot."""
        # (`_numerics()` is called at each use, never held in a local: the DSL carries every local through its dynamic
        # `if`s, and a namespace cannot be carried)
        first = lane * 16
        x = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        gamma = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(16):
            x[c] = Float32(gKv[row, first + c])
            gamma[c] = Float32(gKvGamma[0, first + c])
        parts = []
        for q4 in cutlass.range_constexpr(4):
            sumsq = Float32(0.0)
            for c in cutlass.range_constexpr(4):
                sumsq = sumsq + x[4 * q4 + c] * x[4 * q4 + c]
            parts.append(sumsq)
        # the cache write's butterfly at offsets 1, 2 (inside this lane), then 4, 8, 16 (lanes 1, 2, 4 here)
        total = (parts[0] + parts[1]) + (parts[2] + parts[3])
        for shift in cutlass.range_constexpr(3):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << shift)
        # then its four warps' totals in warp order (lanes 0, 8, 16, 24 here)
        across = Float32(0.0)
        for w in cutlass.range_constexpr(HEAD_DIM // 128):
            across = across + cute.arch.shuffle_sync(total, 8 * w)
        inv = _numerics().rsqrt_approx(across / Float32(HEAD_DIM) + Float32(self.swa_eps))
        for c in cutlass.range_constexpr(16):
            x[c] = Float32(cutlass.BFloat16(x[c] * inv * gamma[c]))
        nope: cutlass.Constexpr = HEAD_DIM - ROPE_DIM
        if first >= nope:
            pos = Int64(gSwaPos[row])
            for q4 in cutlass.range_constexpr(4):
                pair = Int64(first + 4 * q4 - nope) // 2
                for k in cutlass.range_constexpr(2):
                    cos_v = Float32(gSwaCs[pos, pair + Int64(k)])
                    sin_v = Float32(gSwaCs[pos, Int64(ROPE_DIM // 2) + pair + Int64(k)])
                    a = x[4 * q4 + 2 * k]
                    b = x[4 * q4 + 2 * k + 1]
                    x[4 * q4 + 2 * k] = Float32(
                        cutlass.BFloat16(
                            _numerics().fma_rn(cos_v, a, -_numerics().mul_rn(sin_v, b))
                        )
                    )
                    x[4 * q4 + 2 * k + 1] = Float32(
                        cutlass.BFloat16(_numerics().fma_rn(sin_v, a, _numerics().mul_rn(cos_v, b)))
                    )
        local_max = Float32(0.0)
        for c in cutlass.range_constexpr(16):
            v = x[c]
            local_max = _numerics().max_nan(local_max, cute.arch.fmax(v, -v))
        local_max = _numerics().max_nan(local_max, cute.arch.shuffle_sync_bfly(local_max, offset=1))
        group_nan = local_max != local_max
        clamped = local_max
        if clamped < Float32(1.0e-4):
            clamped = Float32(1.0e-4)
        exponent = _numerics().ceil_log2_bits(_numerics().div_rn(clamped, Float32(448.0)))
        scale_byte = (exponent + 127) & 255
        if exponent > 128:
            scale_byte = Int32(255)
        inv_scale = _numerics().ue8m0_to_f32((127 - exponent) & 255)
        if exponent >= 128:
            inv_scale = Float32(0.0)
        if group_nan:
            scale_byte = Int32(0)
        words = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        for q4 in cutlass.range_constexpr(4):
            s0 = _numerics().mul_rn(x[4 * q4], inv_scale)
            s1 = _numerics().mul_rn(x[4 * q4 + 1], inv_scale)
            s2 = _numerics().mul_rn(x[4 * q4 + 2], inv_scale)
            s3 = _numerics().mul_rn(x[4 * q4 + 3], inv_scale)
            word = _numerics().f32x2_to_e4m3x2(s0, s1) | (
                _numerics().f32x2_to_e4m3x2(s2, s3) << Uint32(16)
            )
            if group_nan:
                word = Uint32(0x7F7F7F7F)
            words[q4] = word
        slot = Int64(gSlots[row])
        capacity: cutlass.Constexpr = cute.size(gPool, mode=[0])
        if (slot >= Int64(0)) & (slot < Int64(capacity)):
            for q4 in cutlass.range_constexpr(4):
                for b in cutlass.range_constexpr(4):
                    gPool[slot, first + 4 * q4 + b] = Uint8(
                        (words[q4] >> Uint32(8 * b)) & Uint32(255)
                    )
            if lane % 2 == 0:
                gPool[slot, HEAD_DIM + lane // 2] = Uint8(scale_byte)


QbSwaStoreKernel.fused_kernel.set_name_prefix(
    QbSwaStoreKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------------------------------- host side

import functools  # noqa: E402

import torch  # noqa: E402

# Assumed alignment (bytes) of each tensor argument, the same at compile and launch: the SWA pool view and the index
# tensors are any views (byte / element aligned), the rest are whole allocations or the target's own buffers.
_ALIGN = (16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 8, 1, 4, 16)


@functools.lru_cache(maxsize=None)
def _compiled(
    m: int,
    n: int,
    k: int,
    use_pdl: bool,
    a_rms_eps,
    n_tiles: int,
    bf16_dequant: bool,
    swap_ab: bool,
    release_after_wait: bool,
    swa_eps: float,
    pool_rows: int,
    table_rows: int,
):
    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_from_dlpack
    from tensorrt_llm._torch.modules.low_m_gemm import default_k_warps

    kernel = QbSwaStoreKernel(
        n_extent=n,
        swa_rows=m,
        swa_eps=swa_eps,
        num_rows=m,
        k_extent=k,
        k_warps=default_k_warps(k),
        use_pdl=use_pdl,
        a_rms_norm=a_rms_eps is not None,
        a_rms_eps=a_rms_eps or 0.0,
        n_tiles=n_tiles,
        bf16_dequant=bf16_dequant,
        swap_ab=swap_ab,
        release_after_wait=release_after_wait,
    )
    dev = torch.device("cuda")
    t = dict(device=dev)
    args = (
        torch.empty((m, k), dtype=torch.bfloat16, **t),
        torch.empty((n, k), dtype=torch.uint8, **t),
        torch.empty((n, k // 32), dtype=torch.uint8, **t),
        torch.empty((m, n), dtype=torch.bfloat16, **t),
        torch.empty((m, n), dtype=torch.bfloat16, **t),
        torch.empty((m,), dtype=torch.int32, **t),
        torch.empty((1, 2, 32), dtype=torch.float32, **t),
        torch.empty((1, k if a_rms_eps is not None else 8), dtype=torch.bfloat16, **t),
        torch.empty((m, HEAD_DIM), dtype=torch.bfloat16, **t),
        torch.empty((1, HEAD_DIM), dtype=torch.bfloat16, **t),
        torch.empty((m,), dtype=torch.int64, **t),
        torch.empty((pool_rows, SWA_ROW), dtype=torch.uint8, **t),
        torch.empty((m,), dtype=torch.int32, **t),
        torch.empty((table_rows, ROPE_DIM), dtype=torch.float32, **t),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        *(graph_safe_from_dlpack(a, assumed_align=al) for a, al in zip(args, _ALIGN)),
        stream,
    )


def qb_swa_store_fits(
    m: int, weight: torch.Tensor, kv: torch.Tensor, swa_pool: torch.Tensor
) -> bool:
    """Whether the fused launch serves this call, by shapes and dtypes only (the switch, graph pass and device are the
    caller's): 1..``MAX_ROWS`` rows, an E4M3 Q-B, a bf16 ``[m, 512]`` ``kv`` and a ``[rows, 528]`` uint8 pool view."""
    return (
        1 <= m <= MAX_ROWS
        and weight.dtype == torch.float8_e4m3fn
        and kv.dtype == torch.bfloat16
        and kv.shape == (m, HEAD_DIM)
        and kv.is_contiguous()
        and swa_pool.dtype == torch.uint8
        and swa_pool.dim() == 2
        and swa_pool.shape[1] == SWA_ROW
        and swa_pool.stride(1) == 1
        and swa_pool.stride(0) == SWA_ROW
    )


def qb_swa_store(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    rms_norm,
    n_tiles: int,
    mma_options,
    swa_pool: torch.Tensor,
    swa_slots: torch.Tensor,
    kv: torch.Tensor,
    kv_norm: torch.Tensor,
    kv_eps: float,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    release_after_wait: bool = False,
) -> torch.Tensor:
    """``y = mxfp8_lowm_linear(x, weight, scale, rms_norm=rms_norm, n_tiles=n_tiles, mma_options=mma_options)`` and
    ``csa2_store_rows((swa_pool, swa_slots, kv, (kv_norm, kv_eps), (pos, cos_sin, 64)))`` in one launch; returns y."""
    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_from_dlpack
    from tensorrt_llm._torch.modules.low_m_gemm import (
        _current_cu_stream,
        _no_gamma,
        _rope_placeholders,
        lowm_mma_options,
    )

    m, k = x.shape
    n = weight.shape[0]
    bf16_dequant, swap_ab = lowm_mma_options() if mma_options is None else mma_options
    fn = _compiled(
        m,
        n,
        k,
        TRTLLM_ENABLE_PDL,
        None if rms_norm is None else float(rms_norm[1]),
        n_tiles,
        bool(bf16_dequant),
        bool(swap_ab),
        bool(release_after_wait),
        float(kv_eps),
        int(swa_pool.shape[0]),
        int(cos_sin.shape[0]),
    )
    x = x if x.is_contiguous() else x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    positions, table = _rope_placeholders(m, x.device)
    swa_pos = pos.reshape(-1)
    if swa_pos.dtype != torch.int32 or not swa_pos.is_contiguous():
        swa_pos = swa_pos.to(torch.int32).contiguous()
    slots = swa_slots if swa_slots.is_contiguous() else swa_slots.contiguous()
    tensors = (
        x,
        weight.view(torch.uint8),
        scale,
        out,
        out,
        positions,
        table,
        _no_gamma(x.device) if rms_norm is None else rms_norm[0].view(1, k),
        kv,
        kv_norm.view(1, HEAD_DIM),
        slots,
        swa_pool,
        swa_pos,
        cos_sin,
    )
    fn(
        *(graph_safe_from_dlpack(t, assumed_align=al) for t, al in zip(tensors, _ALIGN)),
        _current_cu_stream(),
    )
    return out
