# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native greedy verification for DeepSeek-V4.1 on SM103."""

import torch

# The CuTe epilogue wins at 16 rows on a replicated GB300 head.
_MAX_GREEDY_ROWS = 12


def prepare_bf16_head(
    weight: torch.Tensor, valid_vocab: int, vocab_offset: int = 0, *, group_size: int = 1
) -> int:
    """Configure the kernel before graph capture. Return the dispatch row limit or zero.

    Args:
        weight: Contiguous CUDA BF16 [vocab, hidden] checkpoint shard.
        valid_vocab: Number of valid rows before vocabulary padding.
        vocab_offset: Global token ID of the first row.
        group_size: Attention-DP ranks sharing the head, or one for a replicated head.
    """
    if (
        not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
        or not 8192 <= valid_vocab <= weight.shape[0]
        or torch.compiler.is_compiling()
        or weight.data_ptr() % 16
    ):
        return 0
    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            return 0
        capacity = torch.ops.trtllm.prepare_bf16_head_sm103(
            weight.get_device(), weight.shape[1], valid_vocab, vocab_offset
        )
    # On the four-way V4.1 Flash shard, native greedy also wins at 4 rows per rank.
    if group_size == 4 and valid_vocab == 32320:
        return capacity
    return min(capacity, _MAX_GREEDY_ROWS)


def try_bf16_head_keys(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    valid_vocab: int,
    keys: torch.Tensor,
    vocab_offset: int = 0,
) -> torch.Tensor | None:
    """Fold BF16 scores into ordered keys on a prepared SM103 device.

    Args:
        x: Contiguous CUDA BF16 [rows, hidden] activations.
        weight: Contiguous CUDA BF16 [vocab, hidden] checkpoint shard.
        valid_vocab: Number of valid rows before vocabulary padding.
        keys: Pre-zeroed CUDA int64 [capacity] accumulator with capacity >= rows.
        vocab_offset: Global token ID of the first row.

    Returns:
        A view of the first rows of keys, or None if the operator declined without writing.
    """
    if not torch.ops.trtllm.bf16_head_argmax_keys_sm103(x, weight, valid_vocab, vocab_offset, keys):
        return None
    return keys[: x.shape[0]]
