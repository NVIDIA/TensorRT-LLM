# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSA indexer: the per-SM schedule of the paged MQA logits kernels, written in place."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.paged_mqa_schedule import (  # noqa: E501
    MAX_ROWS,
    paged_mqa_schedule_into,
    warp_paged_mqa_schedule_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.get_paged_mqa_logits_metadata import (  # noqa: E501
    get_paged_mqa_logits_metadata,
)


class PagedMqaSchedule(OpWrapper):
    """The schedule ``get_paged_mqa_logits_metadata`` computes (DeepGEMM's paged MQA logits
    metadata), written straight into ``out`` (int32 [num_sms + 1, 2]) by one kernel launch;
    returns ``out``. ``context_lens`` is int32 [R, n] with request ``r``'s KV length in
    ``context_lens[r, n - 1]``; ``block_kv`` does not move the schedule.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = get_paged_mqa_logits_metadata.CELLS + (
        Cell(
            why="ll B1 at 190k: one [1, 1] row (the DSL schedule of every verify width)",
            spec=dict(rows=1, next_n=1, lens=(190_000, 190_000), block_kv=64, stagger=0),
        ),
        Cell(
            why="DEP16 B32 at 120k-140k with the w7 in-kernel split: 64 atom rows",
            spec=dict(rows=64, next_n=1, lens=(120_000, 140_000), block_kv=64, stagger=2),
        ),
        Cell(
            why="one warp of strided request lengths with empty rows and split boundaries",
            spec=dict(
                key_counts=(0, 1, 255, 256, 257, 0, 751729, 0) * 4,
                row_stride=3,
                rows=32,
                next_n=1,
                block_kv=64,
            ),
        ),
        Cell(
            why="a full warp of empty requests: every CTA starts past the last row",
            spec=dict(rows=32, next_n=1, lens=(0, 0), block_kv=64, stagger=0),
        ),
        Cell(
            why="the largest row count served",
            spec=dict(rows=MAX_ROWS, next_n=1, lens=(1, 4000), block_kv=64, stagger=0),
        ),
    )
    note = """
    ARCHS lists what was driven: sm_103 (GB300) and sm_107 (VR200).
    A drop-in for get_paged_mqa_logits_metadata at its call sites (the DSA metadata's
    on_update_kv_lens / prepare_scheduler_metadata): same arguments, same integers, but one
    launch writing the persistent buffer in place instead of DeepGEMM's kernel plus a copy, and
    no C++. At most MAX_ROWS (16384) schedule rows; lengths must be non-negative. On SM103,
    up to 32 single-column lengths use one warp per 32 schedule entries. The general kernel
    uses one CTA of 1024 threads. Both wait before reading the lengths.
    """

    def __call__(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> torch.Tensor:
        rows, next_n = context_lens.shape
        if (
            1 <= rows <= 32
            and next_n == 1
            and torch.cuda.get_device_capability(context_lens.device) == (10, 3)
        ):
            return warp_paged_mqa_schedule_into(context_lens, num_sms, out)
        return paged_mqa_schedule_into(context_lens, num_sms, out)

    def reference(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> torch.Tensor:
        """The partition in Python integers (the DeepGEMM entry's reference)."""
        return get_paged_mqa_logits_metadata.reference(context_lens, block_kv, num_sms, out)

    def is_valid(
        self, context_lens: torch.Tensor, block_kv: int, num_sms: int, out: torch.Tensor
    ) -> None:
        device = context_lens.device.index if context_lens.device.index is not None else 0
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        assert num_sms == sms, (
            f"num_sms={num_sms} differs from the device's SM count ({sms}), the logits "
            "kernels' CTA count"
        )
        assert out.dtype == torch.int32 and out.is_contiguous(), "out must be contiguous int32"
        assert tuple(out.shape) == (num_sms + 1, 2)
        assert context_lens.dtype == torch.int32 and context_lens.dim() == 2
        assert context_lens.stride(1) == 1 or context_lens.shape[1] == 1
        assert context_lens.shape[0] <= MAX_ROWS, f"more than {MAX_ROWS} schedule rows"
        if context_lens.numel():
            assert int(context_lens[:, -1].min()) >= 0, "a negative KV length"


paged_mqa_schedule = PagedMqaSchedule()
