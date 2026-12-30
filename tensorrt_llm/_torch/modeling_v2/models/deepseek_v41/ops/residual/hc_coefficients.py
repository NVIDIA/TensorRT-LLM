# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mixes of a Hyper-Connections boundary alone (pre, post, Sinkhorn comb), for a side stream."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mixes import hc_mixes


class HcCoefficients(OpWrapper):
    """`residual [n, hc, d]` -> `(pre [n, hc], post [n, hc], comb [n, hc, hc])`, fp32.

    The coefficient half of a split boundary: the engine's mixer GEMM + sum of squares and `mhc_big_fuse`
    (sigmoid, softmax, Sinkhorn), with the collapse and the layer-input write pointed at a tiny stand-in so no
    residual is read twice. Equal to the plain-torch `hc_mixes` entry. Nothing here depends on the
    boundary's collapse, so the target runs it on a side stream while the sub-layer computes.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="decode rows 6", spec=dict(n=6, d=5120)),
        Cell(why="decode rows 24", spec=dict(n=24, d=5120)),
        Cell(why="decode rows 64: the largest split boundary", spec=dict(n=64, d=5120)),
    )
    note = """
    The product is the engine's (exact fp32 on CUDA cores, or its DeepGEMM TF32 split-K tactic when the
    autotuner picked it), so the band is the `hc_pre_mapping` one. The stand-in buffers are the engine's
    process-wide scratch, grown only outside a CUDA-graph capture: a capture must be preceded by an eager call
    of at least as many rows.
    """

    def __call__(
        self,
        residual: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.modules.mhc.hyper_connection import (
            _coefficient_scratch_pre,
            _coefficient_scratch_residual,
        )
        from tensorrt_llm._torch.modules.mhc.mhc_cuda import mhc_pre_mapping_fused

        n, _, d = residual.shape
        ones = _coefficient_scratch_pre(n, hc_mult, residual.device)
        standin = _coefficient_scratch_residual(n, hc_mult, residual.device)
        post, comb, _, pre = mhc_pre_mapping_fused(
            residual.view(n, hc_mult * d),
            hc_fn,
            residual,
            hc_mult,
            hc_scale,
            hc_base,
            d,
            rms_eps,
            hc_eps,
            hc_eps,
            post_mult,
            sinkhorn_iters,
            pre_mix_ext=ones,
            bigfuse_residual=standin,
        )
        return pre.view(n, hc_mult), post.view(n, hc_mult), comb.view(n, hc_mult, hc_mult)

    def reference(
        self,
        residual: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert post_mult == 2.0, "hc_mixes fixes the post scale at 2"
        return hc_mixes.reference(
            residual, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps
        )

    def is_valid(
        self,
        residual: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == hc_mult == 4, "residual is [n, 4, d]"
        n, _, d = residual.shape
        assert 0 < n, "the kernels do not take an empty grid"
        assert residual.dtype == torch.bfloat16 and residual.is_contiguous() and residual.is_cuda
        assert d % 8 == 0 and residual.data_ptr() % 16 == 0
        mix = (2 + hc_mult) * hc_mult
        assert (
            hc_fn.shape == (mix, hc_mult * d)
            and hc_fn.dtype == torch.float32
            and hc_fn.is_contiguous()
        )
        assert hc_scale.shape == (3,) and hc_scale.dtype == torch.float32
        assert hc_base.shape == (mix,) and hc_base.dtype == torch.float32
        assert sinkhorn_iters >= 1 and post_mult == 2.0


hc_coefficients = HcCoefficients()


FMA_MAX_ROWS = 8  # the engine's `FMA_COEFF_MAX_ROWS` (`mhc_coefficient_fma.MAX_ROWS`)


def _tf32_rows(hidden: int, sinkhorn_iters: int, device: torch.device) -> int | None:
    """Use MMA only for the shape measured on SM103 with five draft tokens."""
    if (hidden, sinkhorn_iters) == (5120, 20) and torch.cuda.get_device_capability(device) == (
        10,
        3,
    ):
        return 6
    return None


def hc_fma_fits(num_tokens: int, hidden: int, mult: int) -> bool:
    """Whether a boundary of `num_tokens` rows takes `hc_coefficients_fma` (a setup-free predicate, shapes only):
    up to 8 rows, 4 copies, a hidden size divisible by 64, an sm_100 / sm_103 / sm_107 device. The engine also
    requires the stream to be replicated over the TP group (attention TP), which is the caller's to know.
    """
    from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_coefficient_fma import (
        MhcCoefficientFmaKernel,
    )

    dev = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (10, 0),
        (10, 3),
        (10, 7),
    )
    return (
        dev
        and 0 < num_tokens <= FMA_MAX_ROWS
        and mult == 4
        and MhcCoefficientFmaKernel.supports(hidden)
    )


def hc_fma_state(
    hc_fn: torch.Tensor,
    hidden: int,
    sinkhorn_iters: int,
    tf32_weight: bool = True,
    smem_carveout: Optional[int] = None,
) -> tuple:
    """`(weight, counter)` of `hc_coefficients_fma` for one boundary, a setup helper called once at load time (never
    under graph capture): `hc_fn` rounded to TF32 as DeepGEMM's `hc_prenorm` rounds it (`tf32_weight`, else FP32), a
    zeroed arrival ticket that only this boundary's (non-overlapping) launches share, every row count's kernel compiled.
    """
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma

    fma.compile_all(
        hidden,
        sinkhorn_iters,
        device=hc_fn.get_device(),
        tf32_rows=_tf32_rows(hidden, sinkhorn_iters, hc_fn.device) if tf32_weight else None,
        smem_carveout=smem_carveout,
    )
    weight = fma.prepare_fma_weight(hc_fn) if tf32_weight else hc_fn.detach().contiguous()
    return weight, fma.fma_counter(hc_fn.device)


class HcCoefficientsFma(OpWrapper):
    """Compute the mixer and sum of squares in one launch. On SM103, six rows with hidden size
    5120 and 20 Sinkhorn iterations use TF32 MMA on the same rounded weights as the FMA path. Both accumulate in FP32.
    The last CTA reduces the partials before the RMS scale, sigmoids and Sinkhorn iterations.
    Both release points request the same 58% shared memory carveout as direct decode, or `smem_carveout` (the same
    results). With `release_after_wait`, dependents can launch after the dependency wait.
    A split-boundary consumer reads the coefficients after its own wait.

    `weight` / `counter` are `hc_fma_state`'s; the other arguments are `hc_coefficients`'s.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="TF32 MMA, six rows", spec=dict(n=6, d=5120)),
        Cell(why="one row", spec=dict(n=1, d=5120)),
        Cell(why="eight rows: the kernel's edge", spec=dict(n=8, d=5120)),
        Cell(
            why="TF32 MMA, six rows, releasing dependents after its wait",
            spec=dict(n=6, d=5120, release=True),
        ),
        Cell(
            why="TP16 LL decode rows 6 at a 0% carveout (the decode shared expert split between replicas)",
            spec=dict(n=6, d=5120, release=True, carveout=0),
        ),
        Cell(
            why="tep8 decode rows 6: the checkpoint's FP32 mixer, no TF32 copy",
            spec=dict(n=6, d=5120, fp32_weight=True),
        ),
        Cell(why="FP32 mixer, one row", spec=dict(n=1, d=5120, fp32_weight=True)),
        Cell(
            why="FP32 mixer, eight rows: the kernel's edge",
            spec=dict(n=8, d=5120, fp32_weight=True),
        ),
    )
    note = """
    FMA and TF32 MMA both use the TF32-rounded weight and BF16 residual with FP32 accumulation.
    Their reduction orders differ. The op tests compare both variants with the float64 reference.
    The FP32 mixer (`tf32_weight=False`) always takes the FMA kernel; only its FP32 summation order differs from the
    reference: within 1e-6.
    """

    def __call__(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        counter: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
        release_after_wait: bool = False,
        smem_carveout: Optional[int] = None,
        tf32_weight: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_coefficient_fma import (
            mhc_coefficients_fma,
        )

        n, _, d = residual.shape
        pre, post, comb = mhc_coefficients_fma(
            residual.view(n, hc_mult * d), weight, hc_scale, hc_base, rms_eps, hc_eps, hc_eps, post_mult,
            sinkhorn_iters, counter, release_after_wait=release_after_wait, smem_carveout=smem_carveout,
            tf32=tf32_weight and n == _tf32_rows(d, sinkhorn_iters, residual.device),
        )  # fmt: skip
        return pre.view(n, hc_mult), post.view(n, hc_mult), comb.view(n, hc_mult, hc_mult)

    def reference(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        counter: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
        release_after_wait: bool = False,
        smem_carveout: Optional[int] = None,
        tf32_weight: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`hc_mixes`' float64 reference on the weight as given (TF32-rounded unless `tf32_weight` is False)."""
        assert post_mult == 2.0, "hc_mixes fixes the post scale at 2"
        return hc_mixes.reference(
            residual, weight, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps
        )

    def is_valid(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        counter: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
        release_after_wait: bool = False,
        smem_carveout: Optional[int] = None,
        tf32_weight: bool = True,
    ) -> None:
        hc_coefficients.is_valid(
            residual, weight, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps, post_mult
        )
        n, _, d = residual.shape
        assert hc_fma_fits(n, d, hc_mult), "1..8 rows, 4 copies, hidden size divisible by 64"
        if tf32_weight and n == _tf32_rows(d, sinkhorn_iters, residual.device):
            from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_coefficient_fma import (
                prepare_fma_weight,
            )

            assert weight.data_ptr() % 16 == 0
            assert torch.equal(
                weight.view(torch.int32), prepare_fma_weight(weight).view(torch.int32)
            ), "TF32-rounded weight from hc_fma_state"
        assert counter.dtype == torch.int32 and counter.numel() == 1, "hc_fma_state's ticket"


hc_coefficients_fma = HcCoefficientsFma()
