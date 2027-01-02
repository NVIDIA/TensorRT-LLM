# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tep16 Reuse layer's Q-B and its SWA cache write in one SM107 launch, with the two entries' bits; at
``kernels/qb_swa_store_verify.ROWS`` rows the NVRTC Q-B sums K over 20 warps instead (another FP32 order)."""

from __future__ import annotations

import functools
from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    _lowm_fits,
    csa2_lowm_launch,
    csa2_mxfp8_linear,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_store_rows,
)


@functools.lru_cache(maxsize=None)
def _sm107_cute_dsl(device_index: int) -> bool:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and torch.cuda.get_device_capability(device_index) == (10, 7)


def csa2_qb_swa_store_capable(device: torch.device) -> bool:
    """Load-time capability of the one launch: an SM107 device with the CuTe DSL (read once per device)."""
    return _sm107_cute_dsl(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def csa2_qb_swa_store_takes(
    m: int, weight: torch.Tensor, kv: torch.Tensor, swa_pool: torch.Tensor
) -> bool:
    """Whether `csa2_qb_swa_store` runs its one launch, by shapes, the decode-graph pass and the device (setup-free):
    SM107 with the CuTe DSL, low-M Q-B rows (`_lowm_fits`), bf16 `[m, 512]` `kv` and a `[rows, 528]` SWA pool view."""
    from ...kernels.qb_swa_store import qb_swa_store_fits

    return (
        weight.is_cuda
        and csa2_qb_swa_store_capable(weight.device)
        and _lowm_fits(m, weight.shape[0], weight.shape[1], weight)
        and qb_swa_store_fits(m, weight, kv, swa_pool)
    )


class Csa2QbSwaStore(OpWrapper):
    """`csa2_mxfp8_linear(x, W, scale, scale_sw, alpha, 0, None, rms_norm)` and the window rows' `csa2_store_rows` in
    one launch, else as two launches in that order (`csa2_qb_swa_store_takes`); returns the query."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="tep16 LL verify step: one request, draft 5 (6 rows), a Reuse layer's q_b of 8 heads (NVRTC launch)",
            spec=dict(m=6),
        ),
        Cell(why="a single decode row", spec=dict(m=1)),
        Cell(why="five rows: the k=4 verify step", spec=dict(m=5)),
        Cell(why="eight rows: the last operand-swapped Q-B", spec=dict(m=8)),
        Cell(
            why="six rows, two of them padding (slot -1): the NVRTC launch skips their SWA rows",
            spec=dict(m=6, skip=(2, 5)),
        ),
        Cell(why="two requests at k5 (12 rows): tiles without the swap", spec=dict(m=12)),
        Cell(why="16 rows: the low-M Q-B's last row count", spec=dict(m=16)),
        Cell(why="17 rows: past the low-M Q-B, the two entries", spec=dict(m=17)),
    )
    note = """
    The Q-B CTAs are `LowMFp8MmaGemmKernel`'s own code and the SWA rows `QuantizeScatterKernel`'s operations in its
    order, so the test compares bytes: the query and the pool bit for bit against the two entries. At the NVRTC
    launch's rows the query is the same products summed in another FP32 order: within one BF16 rounding of theirs.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        alpha: torch.Tensor,
        rms_norm: Tuple[torch.Tensor, float],
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        kv_eps: float,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        release_after_wait: bool = False,
    ) -> torch.Tensor:
        m = x.shape[0]
        if csa2_qb_swa_store_takes(m, weight, kv, swa_pool):
            from ...kernels.qb_swa_store import qb_swa_store
            from ...kernels.qb_swa_store_verify import ROWS as VERIFY_ROWS
            from ...kernels.qb_swa_store_verify import qb_swa_store_verify

            # the 6-row verify step: the NVRTC kernel, its Q-B on the wide K split
            if m in VERIFY_ROWS:
                q = qb_swa_store_verify(
                    x, weight, scale, rms_norm, swa_pool, swa_slots, kv, kv_norm, kv_eps, pos, cos_sin,
                    release_after_wait,
                )  # fmt: skip
                if q is not None:
                    return q
            n_tiles, mma_options = csa2_lowm_launch(m, weight.shape[0], weight.device)
            return qb_swa_store(
                x, weight, scale, rms_norm, n_tiles, mma_options, swa_pool, swa_slots, kv, kv_norm, kv_eps, pos,
                cos_sin, release_after_wait,
            )  # fmt: skip
        q = csa2_mxfp8_linear(x, weight, scale, scale_sw, alpha, 0, None, rms_norm)
        csa2_store_rows(
            (swa_pool, swa_slots, kv, (kv_norm, kv_eps), (pos, cos_sin, 64)), None, None, None
        )
        return q

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        alpha: torch.Tensor,
        rms_norm: Tuple[torch.Tensor, float],
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        kv_eps: float,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        release_after_wait: bool = False,
    ) -> torch.Tensor:
        """The two entries' references: `csa2_mxfp8_linear.reference` (fp32 product of the normalized rows) and
        `csa2_store_rows.reference` writing the pool passed in (pass a copy). `release_after_wait` is ignored."""
        q = csa2_mxfp8_linear.reference(x, weight, scale, scale_sw, alpha, 0, None, rms_norm)
        csa2_store_rows.reference((swa_pool, swa_slots, kv, (kv_norm, kv_eps), (pos, cos_sin, 64)))
        return q

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        alpha: torch.Tensor,
        rms_norm: Tuple[torch.Tensor, float],
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        kv_eps: float,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        release_after_wait: bool = False,
    ) -> None:
        m, k = x.shape
        assert x.dtype == torch.bfloat16 and x.stride(-1) == 1, "x is bf16 with unit column stride"
        assert (
            weight.dtype == torch.float8_e4m3fn
            and weight.shape[1] == k
            and scale.shape == (weight.shape[0], k // 32)
        )
        assert rms_norm is not None and rms_norm[0].shape == (k,), (
            "the Q-B of a Reuse layer folds the q_norm"
        )
        assert swa_pool.dtype == torch.uint8 and swa_pool.dim() == 2 and swa_pool.shape[1] == 528, (
            "the SWA pool is a [rows, 528] uint8 view"
        )
        assert swa_slots.dtype == torch.int64 and swa_slots.shape == (m,), (
            "swa_slots are int64 [m] flat rows"
        )
        assert kv.dtype == torch.bfloat16 and kv.shape == (m, 512), "kv is bf16 [m, 512]"
        assert kv_norm.dtype == torch.bfloat16 and kv_norm.numel() == 512
        assert pos.dtype == torch.int32 and pos.shape == (m,)
        assert cos_sin.dtype == torch.float32 and cos_sin.dim() == 2 and cos_sin.shape[1] == 64, (
            "cos_sin is the engine's [P, 64] fp32 table (csa2_stock_rope_table)"
        )


csa2_qb_swa_store = Csa2QbSwaStore()
