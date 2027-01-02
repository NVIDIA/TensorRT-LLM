# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 tcgen05 mHC coefficients with a five-stage, 128-wide K pipeline.

The TF32 weight is stored as two BF16 parts. Both projections, the four K slices and the
FP32 reduction order match MhcCoefficientTcKernel. Only the persistent grid size is tuned.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)

from . import mhc_boundary
from . import mhc_coefficient_tc as tc
from .mhc_boundary import MULT, bf16x2_hi, bf16x2_lo, lds_v4_u32


class MhcCoefficientTcV2Kernel(tc.MhcCoefficientTcKernel):
    """Load two swizzle planes per stage and reuse the idle pipeline for the final reduction."""

    bk = 128
    stages = 5  # 44 KiB per stage, leaving space for barriers and mixer parameters.
    exact_stages = 4  # 52 KiB per stage with the exact split's weight rows

    # Keep a distinct kernel object so the profiler name does not overwrite V1's name.
    @cute.kernel
    def kernel(
        self,
        mma,
        tma_a,
        gA_tma,
        tma_b,
        gB_tma,
        sA_l,
        sB_l,
        scale,
        base,
        partials,
        counters,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
    ) -> None:
        self._pipeline(
            mma,
            tma_a,
            gA_tma,
            tma_b,
            gB_tma,
            sA_l,
            sB_l,
            scale,
            base,
            partials,
            counters,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            ctas,
        )

    @cute.jit
    def square_sums(self, smem_a, j, tidx, lane, full, empty) -> Float32:
        """Pair independent accumulators, keeping each lane's original low/high FMA order."""
        sq = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        sq.fill(0.0)
        swz = tidx % 8
        for kb in cutlass.range(self.kb, unroll=1):
            it = j * self.kb + kb
            s = it % self.stages
            cute.arch.mbarrier_wait(full + s, (it // self.stages) & 1)
            # Each stage contains two 128-byte swizzle planes of TILE rows.
            for plane in cutlass.range_constexpr(2):
                row = smem_a + ((2 * s + plane) * tc.TILE + tidx) * 128
                for c in cutlass.range_constexpr(0, 8, 2):
                    a = lds_v4_u32(row + (c ^ swz) * 16)
                    b = lds_v4_u32(row + ((c + 1) ^ swz) * 16)
                    pair = (sq[c], sq[c + 1])
                    for x in cutlass.range_constexpr(4):
                        lo = (bf16x2_lo(a[x]), bf16x2_lo(b[x]))
                        hi = (bf16x2_hi(a[x]), bf16x2_hi(b[x]))
                        pair = cute.arch.fma_packed_f32x2(lo, lo, pair)
                        pair = cute.arch.fma_packed_f32x2(hi, hi, pair)
                    sq[c], sq[c + 1] = pair
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(empty + s)
        return ((sq[0] + sq[1]) + (sq[2] + sq[3])) + ((sq[4] + sq[5]) + (sq[6] + sq[7]))


MhcCoefficientTcV2Kernel.kernel.set_name_prefix(
    MhcCoefficientTcV2Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# Four slices per tile. Both grids are identical through eight tiles.
CTA_CAPS = (32, 64)
SINGLE_GRID_ROWS = min(CTA_CAPS) // tc.SLICES * tc.TILE
TUNING_BUCKETS = (1152, 1536, 2048)
_OP = "mhc_coef_tc_v2::max_ctas"
_TUNING = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            input_idx=0,
            dim_idx=0,
            gen_tuning_buckets=TUNING_BUCKETS,
            map_to_tuning_buckets=lambda m: next(
                (b for b in TUNING_BUCKETS if m <= b), TUNING_BUCKETS[-1]
            ),
        ),
    ),
    # Attention-DP ranks can see different row counts. The decoder merges at the end of warmup.
    distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    cold_l2_flush_bytes=128 * 1024 * 1024,
)


class MhcCoefV2TunableRunner(TunableRunner):
    """Tune the persistent CTA cap without changing the K partition or summation order."""

    primes_cached_tactics = True

    def __init__(self, hidden: int, sinkhorn_iters: int, deferred_sinkhorn: bool = False) -> None:
        self.hidden = hidden
        self.sinkhorn_iters = sinkhorn_iters
        self.deferred_sinkhorn = deferred_sinkhorn

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> list[int]:
        return list(CTA_CAPS)

    def forward(
        self, inputs: list[torch.Tensor], *, tactic: int = -1, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, weight, scale, base, counters = inputs
        cap = max(CTA_CAPS) if tactic == -1 else tactic
        if cap not in CTA_CAPS:
            raise ValueError(f"max_ctas must be one of {CTA_CAPS}")
        pre, post, comb = tc.mhc_coefficients_tc(
            residual,
            weight,
            scale,
            base,
            kwargs["rms_eps"],
            kwargs["hc_eps"],
            kwargs["sinkhorn_eps"],
            kwargs["post_mult"],
            0 if self.deferred_sinkhorn else self.sinkhorn_iters,
            counters,
            kernel_cls=MhcCoefficientTcV2Kernel,
            max_ctas=cap,
        )
        if self.deferred_sinkhorn:
            mhc_boundary.mhc_sinkhorn(comb, kwargs["sinkhorn_eps"], self.sinkhorn_iters)
        return pre, post, comb


def mhc_coefficients_tc_v2(
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    sinkhorn_iters: int,
    counters: torch.Tensor,
    *,
    max_ctas: int | None = None,
    deferred_sinkhorn: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute coefficients from BF16 [M, 4, H] and the prepared TF32 weight [48, 4*H] or the exact
    split of the FP32 mixer [80, 4*H].

    Set ``max_ctas`` to 32 or 64 to override automatic selection.
    Set ``deferred_sinkhorn`` to normalize the combination matrix in a separate launch.
    """
    if (
        not residual.is_cuda
        or residual.device.index != torch.cuda.current_device()
        or torch.cuda.get_device_capability(residual.device) != (10, 3)
        or residual.dtype != torch.bfloat16
        or residual.ndim != 3
        or residual.shape[1] != MULT
        or not residual.is_contiguous()
        or not MhcCoefficientTcV2Kernel.supports(residual.shape[2])
    ):
        raise ValueError(
            "Expected a contiguous BF16 [M, 4, H] residual on the current SM103 device"
        )
    if max_ctas is not None and max_ctas not in CTA_CAPS:
        raise ValueError(f"max_ctas must be one of {CTA_CAPS}")
    hidden = residual.shape[2]
    capturing = torch.cuda.is_current_stream_capturing()
    exact = weight.shape[0] == tc.N_EXACT
    if capturing and (
        not tc.compiled(
            hidden, 0 if deferred_sinkhorn else sinkhorn_iters, MhcCoefficientTcV2Kernel, exact
        )
        or (deferred_sinkhorn and ("sinkhorn", sinkhorn_iters) not in mhc_boundary._COMPILED)
    ):
        raise RuntimeError("Warm up mHC coefficients before CUDA graph capture")
    inputs = [residual, weight, scale, base, counters]
    runner = _runner(hidden, sinkhorn_iters, deferred_sinkhorn)
    kwargs = dict(rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn_eps=sinkhorn_eps, post_mult=post_mult)
    tactic = -1 if max_ctas is None else max_ctas
    if max_ctas is None and SINGLE_GRID_ROWS < residual.shape[0] <= TUNING_BUCKETS[-1]:
        tuner = AutoTuner.get()
        if not (tuner.is_tuning_mode and capturing):
            _, tactic = tuner.choose_one(_OP, [runner], _TUNING, inputs, **kwargs)
    return runner(inputs, tactic=tactic, **kwargs)


@functools.cache
def _runner(hidden: int, iters: int, deferred: bool) -> MhcCoefV2TunableRunner:
    return MhcCoefV2TunableRunner(hidden, iters, deferred)
