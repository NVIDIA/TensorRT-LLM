# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The overlap scheduler's speculative step correction as one launch of the sm_107 op
``trtllm::minimax_m3_sm107_tp8_spec_offsets`` (``RuntimeHooks.spec_offsets_op``): the runner's two int32 adds."""

from __future__ import annotations

import functools

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

# The engagement line is logged once per process (module state: __call__ reads no instance state).
_ENGAGED: list = []


@functools.cache
def _op_registered() -> bool:
    """Whether this build registers ``trtllm::minimax_m3_sm107_tp8_spec_offsets``: a build capability, resolved once
    per process when the hooks are built (``available()``), never per step."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

    try:
        torch.ops.trtllm.minimax_m3_sm107_tp8_spec_offsets
    except AttributeError:  # the op namespace's answer for an operator this build does not register
        return False
    return True


class V41SpecOffsets(OpWrapper):
    """``positions += position_offsets`` and ``kv_lens += kv_lens_offsets`` (int32, contiguous 1-D) in one launch;
    ``__call__`` writes nothing and returns False for any other layout."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="LL: 1 request, k5 (6 rows)", spec=dict(tokens=6, seqs=1)),
        Cell(why="MID DEP16 rank: 42 requests, k5", spec=dict(tokens=252, seqs=42)),
        Cell(why="HI DEP16 rank: 192 requests, k3", spec=dict(tokens=768, seqs=192)),
        Cell(why="wrap-around values", spec=dict(tokens=8, seqs=2, wrap=True)),
    )

    note = "Integer adds: the reference (the two in-place ATen adds) is exact."

    @staticmethod
    def available() -> bool:
        """Whether this build carries the op (the sm_107 TensorRT-LLM builds)."""
        return _op_registered()

    def __call__(self, pos, pos_off, kv, kv_off) -> bool:
        ts = (pos, pos_off, kv, kv_off)
        if (
            any(
                t.dtype != torch.int32 or t.dim() != 1 or t.stride(0) != 1 or not t.is_cuda
                for t in ts
            )
            or pos.numel() != pos_off.numel()
            or kv.numel() != kv_off.numel()
        ):
            return False
        torch.ops.trtllm.minimax_m3_sm107_tp8_spec_offsets(pos, pos_off, kv, kv_off)
        if not _ENGAGED:
            _ENGAGED.append(True)
            logger.info(
                "modeling_v2 deepseek_v41 step hooks: speculative step corrections in one launch (spec_offsets_op) "
                "taken"
            )
        return True

    def reference(self, pos, pos_off, kv, kv_off) -> None:
        pos += pos_off
        kv += kv_off

    def is_valid(self, pos, pos_off, kv, kv_off) -> None:
        assert pos.numel() == pos_off.numel() and kv.numel() == kv_off.numel(), (
            "equal lengths per pair"
        )


v41_spec_offsets = V41SpecOffsets()
