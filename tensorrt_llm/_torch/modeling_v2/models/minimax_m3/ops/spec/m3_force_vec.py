# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request forced accepted counts of a fractional forced acceptance, drawn as the in-tree worker draws them."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3_force_vec import (
    force_vec_kernel,
    force_vec_req_kernel,
)


class M3ForceVec(OpWrapper):
    """Bump ``counter`` (int64 [1]) by one, then for each of the ``batch_size`` requests ``b`` write
    ``min(base_total + (pool[(c * counter_stride + b * slot_stride) & pool_mask] < frac), max_total)`` into ``out``
    (int32), ``c`` the bumped counter: the in-tree ``_apply_force_accepted_tokens`` draw over its fixed-seed fp32
    ``pool``. ``block`` is the launch width (a power of two >= batch_size; 16, 32 or 64 are compiled at warmup).

    Only the forced-acceptance testing knob (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` with a fractional part)
    runs it.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one request, fraction 0.5", spec=dict(batch=1, block=16, frac=0.5)),
        Cell(why="eight requests, fraction 0.3", spec=dict(batch=8, block=16, frac=0.3)),
    )

    note = """
    Integer arithmetic and one fp32 comparison: `reference` must match exactly.
    """

    def __call__(
        self,
        pool,
        counter,
        out,
        batch_size,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        block,
    ):
        force_vec_kernel[(1,)](
            pool,
            counter,
            out,
            batch_size,
            base_total,
            max_total,
            frac,
            counter_stride,
            slot_stride,
            pool_mask,
            BLOCK=block,
        )
        return out

    def is_valid(
        self,
        pool,
        counter,
        out,
        batch_size,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        block,
    ) -> None:
        """One CTA of ``block`` slots writes ``out[:batch_size]`` as packed memory and reads ``pool[idx & pool_mask]``
        packed (``kernels/m3_force_vec.force_vec_kernel``): rows past ``block`` are never written, a strided ``out`` or
        ``pool`` is read / written as other memory, and a mask past the pool reads past it."""
        assert batch_size <= block, (
            f"{batch_size} rows but one block of {block} slots: the rest are never written"
        )
        assert out.is_contiguous() and out.numel() >= batch_size, (
            "out must hold batch_size packed rows"
        )
        assert pool.is_contiguous() and 0 <= pool_mask < pool.numel(), (
            "pool_mask must index the packed pool"
        )

    def reference(
        self,
        pool,
        counter,
        out,
        batch_size,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        block,
    ):
        """The counts (a new tensor; ``counter`` and ``out`` are not written)."""
        c = int(counter.item()) + 1
        slots = torch.arange(batch_size, dtype=torch.int64, device=pool.device)
        idx = (c * counter_stride + slots * slot_stride) & pool_mask
        r = pool[idx]
        return torch.clamp(base_total + (r < frac).to(torch.int32), max=max_total).to(torch.int32)


m3_force_vec = M3ForceVec()


class M3ForceVecReq(OpWrapper):
    """For each of the ``batch_size`` requests ``b`` write
    ``min(base_total + (pool[(keys[b] * key_stride) & pool_mask] < frac), max_total)`` into ``out`` (int32):
    one draw per request at its own key (its KV length at the verify), no shared counter. ``block`` is the launch
    width (a power of two >= batch_size; 16, 32 or 64 are compiled at warmup).

    Only the forced-acceptance testing knob (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` with a fractional part)
    runs it.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one request, fraction 0.5", spec=dict(batch=1, block=16, frac=0.5)),
        Cell(why="two requests, fraction 0.3", spec=dict(batch=2, block=16, frac=0.3)),
    )

    note = """
    Integer arithmetic and one fp32 comparison: `reference` must match exactly.
    """

    def __call__(
        self, pool, keys, out, batch_size, base_total, max_total, frac, key_stride, pool_mask, block
    ):
        force_vec_req_kernel[(1,)](
            pool,
            keys,
            out,
            batch_size,
            base_total,
            max_total,
            frac,
            key_stride,
            pool_mask,
            BLOCK=block,
        )
        return out

    def is_valid(
        self, pool, keys, out, batch_size, base_total, max_total, frac, key_stride, pool_mask, block
    ) -> None:
        """As ``M3ForceVec.is_valid``, and the request keys are read packed (``keys + slot``)."""
        assert batch_size <= block, (
            f"{batch_size} rows but one block of {block} slots: the rest are never written"
        )
        assert out.is_contiguous() and out.numel() >= batch_size, (
            "out must hold batch_size packed rows"
        )
        assert keys.is_contiguous() and keys.numel() >= batch_size, (
            "keys must hold batch_size packed keys"
        )
        assert pool.is_contiguous() and 0 <= pool_mask < pool.numel(), (
            "pool_mask must index the packed pool"
        )

    def reference(
        self, pool, keys, out, batch_size, base_total, max_total, frac, key_stride, pool_mask, block
    ):
        """The counts (a new tensor; ``out`` is not written)."""
        k = keys[:batch_size].to(torch.int64)
        r = pool[(k * key_stride) & pool_mask]
        return torch.clamp(base_total + (r < frac).to(torch.int32), max=max_total).to(torch.int32)


m3_force_vec_req = M3ForceVecReq()
