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
"""Zero the rows a routed experts kernel accumulates into."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from .routing import MoeSortOutputs

# Maximum row count cleared on the side stream. Only small decode batches gain
# from overlapping the row clear with FC1. On large prefill batches,
# record_stream keeps the caching allocator from reusing those large output
# blocks and forces synchronizing cudaFree calls.
ASYNC_OUTPUT_MEMSET_MAX_TOKENS = 1024


def should_overlap_output_clear(
    output: torch.Tensor,
    memset_stream: torch.cuda.Stream | None,
) -> bool:
    """Return whether to clear output rows on the side stream."""
    return memset_stream is not None and output.shape[0] <= ASYNC_OUTPUT_MEMSET_MAX_TOKENS


def clear_expert_output(
    output: torch.Tensor,
    tables: MoeSortOutputs,
    tile_size: int,
    top_k: int,
    ep_size: int,
    enable_alltoall: bool,
    *,
    expert_counts: torch.Tensor | None = None,
    expert_capacity: int = 0,
) -> None:
    """Clear the rows selected by direct expert counts or by the routing tables."""
    if expert_counts is not None:
        torch.ops.trtllm.moe_output_memset_from_expert_counts_inplace(
            input=output,
            expert_counts=expert_counts,
            expert_capacity=expert_capacity,
            ep_size=ep_size,
            enable_alltoall=enable_alltoall,
        )
        return
    torch.ops.trtllm.moe_output_memset_inplace(
        input=output,
        tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx=tables.expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=tables.num_non_exiting_tiles,
        tile_tokens_dim=tile_size,
        top_k=top_k,
        ep_size=ep_size,
        enable_alltoall=enable_alltoall,
    )


@contextmanager
def clear_output_during_fc1(
    output: torch.Tensor,
    tables: MoeSortOutputs,
    tile_size: int,
    top_k: int,
    ep_size: int,
    enable_alltoall: bool,
    memset_stream: torch.cuda.Stream | None,
    main_event: torch.cuda.Event | None,
    memset_event: torch.cuda.Event | None,
    *,
    expert_counts: torch.Tensor | None = None,
    expert_capacity: int = 0,
) -> Iterator[None]:
    """Overlap the row clear with FC1 for small batches when a side stream is available."""
    if not should_overlap_output_clear(output, memset_stream):
        yield
        clear_expert_output(
            output,
            tables,
            tile_size,
            top_k,
            ep_size,
            enable_alltoall,
            expert_counts=expert_counts,
            expert_capacity=expert_capacity,
        )
        return
    assert memset_stream is not None and main_event is not None and memset_event is not None
    main_stream = torch.cuda.current_stream(output.device) if output.is_cuda else None
    main_event.record(main_stream)
    output.record_stream(memset_stream)
    with torch.cuda.stream(memset_stream):
        main_event.wait(memset_stream)
        clear_expert_output(
            output,
            tables,
            tile_size,
            top_k,
            ep_size,
            enable_alltoall,
            expert_counts=expert_counts,
            expert_capacity=expert_capacity,
        )
        memset_event.record(memset_stream)
    try:
        yield
    finally:
        # A failed FC1 can still leave a write to the caller's output in flight.
        memset_event.wait(main_stream)
