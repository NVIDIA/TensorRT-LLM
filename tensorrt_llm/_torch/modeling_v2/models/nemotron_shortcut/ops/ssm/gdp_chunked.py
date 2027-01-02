# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for cuDNN chunked GDP prefill and FP16/FP32 state pool transfers."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_chunked import (
    _SUPPORTED_KEY_DIM,
    _SUPPORTED_VALUE_DIM,
    MIN_CONTEXT_TOKENS,
    MIN_CONTEXT_TOKENS_DEP,
    chunked_prefill,
    gather_state_to_fp32,
    scatter_fp32_to_state,
    supports_chunked_prefill,
    warm_up_chunked_prefill,
    zero_fresh_states,
)
from .gdp_recurrent import gdp_prefill_reference


class GdpStateGatherFp32(OpWrapper):
    """Gather state rows into reusable FP32 scratch, zeroing fresh or inactive (-1) rows."""

    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="FP16 state gather aligned to 1024", spec=dict(heads=8, dv=64, dk=128)),
        Cell(why="FP16 state gather non-1024 fallback", spec=dict(heads=4, dv=16, dk=32)),
    )

    def __call__(
        self,
        src_pool: torch.Tensor,
        dst_fp32: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        any_resumed: bool,
    ) -> None:
        gather_state_to_fp32(src_pool, dst_fp32, slots, resumed, any_resumed)

    def reference(
        self,
        src_pool: torch.Tensor,
        dst_fp32: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        any_resumed: bool,
    ) -> None:
        n = slots.numel()
        dst_fp32[:n].zero_()
        if not any_resumed:
            return
        for idx, (slot, is_resumed) in enumerate(zip(slots.tolist(), resumed.tolist())):
            if slot >= 0 and is_resumed:
                dst_fp32[idx].copy_(src_pool[slot].float())

    def is_valid(
        self,
        src_pool: torch.Tensor,
        dst_fp32: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        any_resumed: bool,
    ) -> None:
        del any_resumed
        assert src_pool.ndim == 4 and dst_fp32.ndim == 4
        assert dst_fp32.dtype == torch.float32
        assert dst_fp32.shape[1:] == src_pool.shape[1:]
        assert slots.ndim == 1 and resumed.ndim == 1
        assert dst_fp32.shape[0] >= slots.numel() and resumed.numel() == slots.numel()


class GdpStateScatter(OpWrapper):
    """Cast and scatter FP32 final states back into reduced-precision state pool."""

    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="FP32->FP16 state scatter aligned to 1024", spec=dict(heads=8, dv=64, dk=128)),
        Cell(
            why="FP32->FP16 state scatter fallback with slot -1", spec=dict(heads=4, dv=16, dk=32)
        ),
    )

    def __call__(
        self,
        src_fp32: torch.Tensor,
        dst_pool: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        scatter_fp32_to_state(src_fp32, dst_pool, slots)

    def reference(
        self,
        src_fp32: torch.Tensor,
        dst_pool: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        for idx, slot in enumerate(slots.tolist()):
            if slot >= 0:
                dst_pool[slot].copy_(src_fp32[idx].to(dst_pool.dtype))

    def is_valid(
        self,
        src_fp32: torch.Tensor,
        dst_pool: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        assert src_fp32.ndim == 4 and dst_pool.ndim == 4
        assert src_fp32.dtype == torch.float32
        assert src_fp32.shape[1:] == dst_pool.shape[1:]
        assert slots.ndim == 1 and src_fp32.shape[0] >= slots.numel()


class GdpChunkedPrefill(OpWrapper):
    """Chunked GDP prefill via cuDNN, updating ``pool`` in place."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="multi-sequence chunked GDP prefill", spec=dict(lengths=(64, 128), heads=8, m=3)),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        cu_seqlens: torch.Tensor,
        any_resumed: bool = True,
        cu_seqlens_cpu: torch.Tensor | None = None,
        longest: int = 0,
        g_lin: torch.Tensor | None = None,
        skip_zero: bool = False,
        slots_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        return chunked_prefill(
            q,
            k,
            v,
            log_decay,
            beta,
            pool,
            slots,
            resumed,
            cu_seqlens,
            any_resumed=any_resumed,
            cu_seqlens_cpu=cu_seqlens_cpu,
            longest=longest,
            g_lin=g_lin,
            skip_zero=skip_zero,
            slots_cpu=slots_cpu,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        cu_seqlens: torch.Tensor,
        any_resumed: bool = True,
        cu_seqlens_cpu: torch.Tensor | None = None,
        longest: int = 0,
        g_lin: torch.Tensor | None = None,
        skip_zero: bool = False,
        slots_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        del any_resumed, cu_seqlens_cpu, longest, g_lin, skip_zero, slots_cpu
        return gdp_prefill_reference(q, k, v, log_decay, beta, pool, slots, resumed, cu_seqlens)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        cu_seqlens: torch.Tensor,
        any_resumed: bool = True,
        cu_seqlens_cpu: torch.Tensor | None = None,
        longest: int = 0,
        g_lin: torch.Tensor | None = None,
        skip_zero: bool = False,
        slots_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        del any_resumed, cu_seqlens_cpu, g_lin, skip_zero, slots_cpu
        assert q.is_cuda and q.ndim == 3 and k.ndim == 4 and v.ndim == 4 and pool.ndim == 4
        assert beta.ndim == 3 and log_decay.ndim == 2
        assert (
            k.device
            == v.device
            == log_decay.device
            == beta.device
            == pool.device
            == slots.device
            == resumed.device
            == cu_seqlens.device
            == q.device
        )
        assert q.shape[-1] == _SUPPORTED_KEY_DIM and v.shape[-1] == _SUPPORTED_VALUE_DIM
        assert q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        assert log_decay.dtype == torch.float32 and pool.dtype == torch.float32
        assert slots.ndim == 1 and slots.is_contiguous() and slots.dtype == torch.int32
        assert (
            cu_seqlens.ndim == 1 and cu_seqlens.is_contiguous() and cu_seqlens.dtype == torch.int32
        )
        assert resumed.ndim == 1 and resumed.numel() == slots.numel()
        assert cu_seqlens.numel() == slots.numel() + 1
        assert isinstance(longest, int) and not isinstance(longest, bool) and longest >= 0


gdp_state_gather_fp32 = GdpStateGatherFp32()
gdp_state_scatter = GdpStateScatter()
gdp_chunked_prefill = GdpChunkedPrefill()

__all__ = [
    "GdpChunkedPrefill",
    "GdpStateGatherFp32",
    "GdpStateScatter",
    "MIN_CONTEXT_TOKENS",
    "MIN_CONTEXT_TOKENS_DEP",
    "chunked_prefill",
    "gather_state_to_fp32",
    "gdp_chunked_prefill",
    "gdp_state_gather_fp32",
    "gdp_state_scatter",
    "scatter_fp32_to_state",
    "supports_chunked_prefill",
    "warm_up_chunked_prefill",
    "zero_fresh_states",
]
