# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA KV-length correction of a speculative step in one launch (`RuntimeHooks.msa.kv_update`).

`trtllm::minimax_m3_msa_kv_update` writes, under its operand requirements, what the MSA metadata's KV-length update
derives with torch lines: msa_seq_lens[b] = min(kv_lens[b], staged[b]), cu_kv_lens its exclusive prefix sum, and the
out_cache_loc / n_valid_blocks of each query token through the block table. Any other operands keep the torch lines.
"""

from typing import Optional

import torch

from . import tail_kernels as _tk


def msa_kv_update(
    kv_lens: torch.Tensor,
    kv_lens_staged: torch.Tensor,
    seq_lens: torch.Tensor,
    q_batch_row: torch.Tensor,
    q_intra: torch.Tensor,
    block_table: torch.Tensor,
    tokens_per_block: int,
    batch: int,
    total_q: int,
    msa_seq_lens: torch.Tensor,
    cu_kv_lens: Optional[torch.Tensor],
    out_cache_loc: torch.Tensor,
    n_valid_blocks: Optional[torch.Tensor],
) -> bool:
    """Run the one-launch correction; False (nothing written) for operands the op does not take."""
    ts = [
        kv_lens,
        kv_lens_staged,
        seq_lens,
        q_batch_row,
        q_intra,
        block_table,
        msa_seq_lens,
        out_cache_loc,
    ]
    ts += [t for t in (cu_kv_lens, n_valid_blocks) if t is not None]
    if (
        any(t.dtype != torch.int32 or not t.is_cuda for t in ts)
        or block_table.dim() != 2
        or block_table.stride(1) != 1
    ):
        return False
    if any(not t.is_contiguous() for t in ts if t is not block_table):
        return False
    if (
        kv_lens.numel() < batch
        or kv_lens_staged.numel() < batch
        or seq_lens.numel() < batch
        or msa_seq_lens.numel() < batch
        or q_batch_row.numel() < total_q
        or q_intra.numel() < total_q
        or out_cache_loc.numel() < total_q
        or (cu_kv_lens is not None and cu_kv_lens.numel() < batch + 1)
        or (n_valid_blocks is not None and n_valid_blocks.numel() < total_q)
    ):
        return False
    torch.ops.trtllm.minimax_m3_msa_kv_update(
        kv_lens,
        kv_lens_staged,
        seq_lens,
        q_batch_row,
        q_intra,
        block_table,
        tokens_per_block,
        batch,
        total_q,
        msa_seq_lens,
        cu_kv_lens,
        out_cache_loc,
        n_valid_blocks,
    )
    _tk.log_once("prologue_kv_update", "PROLOGUE: MSA KV-length correction in one launch")
    return True


def available() -> bool:
    """Whether this build registers the op."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    return hasattr(torch.ops.trtllm, "minimax_m3_msa_kv_update")
