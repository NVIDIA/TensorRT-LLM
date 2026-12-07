# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Move periodic GDN checkpoint state into reserved recurrent-state slots."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modules.fla.fused_state_io import cast_scatter_fp32_vk_to_vk

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.multi_snapshot import (
        PeriodicSnapshotBatch,
    )


def gather_conv_snapshot_windows(
    mixed_qkv: torch.Tensor, token_indices: torch.Tensor, count: int, width: int
) -> torch.Tensor:
    """Gather raw convolution inputs ending at each checkpoint.

    ``mixed_qkv`` is ``[tokens, channels]``; integer ``token_indices`` has
    ``count * width`` entries. Returns ``[count, channels, width]``.
    """
    return (
        mixed_qkv.index_select(0, token_indices)
        .view(count, width, mixed_qkv.shape[-1])
        .transpose(1, 2)
        .contiguous()
    )


def store_gdn_snapshots(
    ssm_states: torch.Tensor,
    conv_states: torch.Tensor,
    checkpoint_states: torch.Tensor,
    conv_windows: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Write one layer's packed SSM and convolution checkpoints to its slots.

    ``ssm_states`` is ``[pool_slots, heads, value_dim, key_dim]`` and
    ``conv_states`` is ``[pool_slots, channels, width]``. FP32
    ``checkpoint_states`` has one SSM row per integer slot index;
    ``conv_windows`` is ``[count, channels, width]`` and ``slots`` is ``[count]``.
    """
    cast_scatter_fp32_vk_to_vk(checkpoint_states, ssm_states, slots)
    conv_states.index_copy_(0, slots.to(torch.long), conv_windows.to(conv_states.dtype))


def scan_gdn_with_snapshots(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    live_slots: torch.Tensor,
    snapshot: "PeriodicSnapshotBatch",
    output: torch.Tensor | None,
    *,
    scan: Callable,
    use_cp: Callable[[int], bool | str],
    g_is_linear: bool,
) -> torch.Tensor:
    """Scan packed inputs through the state saved at each snapshot boundary.

    ``query`` and ``key`` are ``[1, tokens, key_heads, key_dim]``; ``value``
    and ``output`` are ``[1, tokens, value_heads, value_dim]``. ``g`` and
    ``beta`` are ``[1, tokens, value_heads]``. ``ssm_states`` is a recurrent
    cache-dtype pool ``[slots, value_heads, value_dim, key_dim]``. The integer
    ``live_slots`` contains the one context's slot; ``snapshot.slots`` and
    ``snapshot.segment_cu_seqlens`` contain its checkpoint slots and int32
    segment lengths. Each segment resumes from the preceding stored state.
    """
    positions = snapshot.host_positions
    if len(positions) != snapshot.slots.numel():
        raise ValueError("Periodic snapshot positions and slots differ")
    initial = ssm_states.index_select(0, live_slots.to(torch.long))
    results = []
    start = 0
    for row, end in enumerate((*positions, query.shape[1])):
        cu = snapshot.segment_cu_seqlens[row]
        segment_output = None if output is None else output[:, start:end]
        result, final = scan(
            q=query[:, start:end],
            k=key[:, start:end],
            v=value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu,
            head_first=False,
            use_qk_l2norm_in_kernel=False,
            output=segment_output,
            use_cp=use_cp(end - start),
            g_is_linear=g_is_linear,
        )
        destination = snapshot.slots[row : row + 1] if row < len(positions) else live_slots
        destination = destination.to(torch.long)
        ssm_states.index_copy_(0, destination, final.to(ssm_states.dtype))
        if row < len(positions):
            initial = ssm_states.index_select(0, destination)
        results.append(result)
        start = end
    return output if output is not None else torch.cat(results, dim=1)
