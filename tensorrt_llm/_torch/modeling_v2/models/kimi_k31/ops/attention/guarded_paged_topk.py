# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB300 ordered paged top-k for FP32 indexer scores with producer-checked pitch padding."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from .dep_paged_topk import _legacy_fused_remap
from .indexer_topk_decode_gvr import IndexerTopkDecodeGvrPaged, _spec, _split_launch


class GuardedPagedTopK(IndexerTopkDecodeGvrPaged):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(
            why=f"DEP {'WIDE' if wide else 'row-split'}, {batch * 6} causal rows",
            spec=_spec(batch, 6, (1, 260_000), pool=True, wide_k5=wide, max_seq_len=(1 << 20) + 14),
        )
        for batch in (20, 26)
        for wide in (True, False)
    )
    CELLS += tuple(
        Cell(
            why=f"DEP zero-EPLB expert scratch at {batch * 6} causal rows",
            spec=dict(
                _spec(batch, 6, (1, 260_000), pool=True, wide_k5=True, max_seq_len=(1 << 20) + 14),
                expert_scratch=True,
            ),
        )
        for batch in (20, 25)
    )
    CELLS += tuple(
        Cell(
            why=f"DEP28 B{batch} staged finite crossing bin with borrowed expert scratch",
            spec=dict(
                _spec(
                    batch,
                    6,
                    (1, 260_000),
                    pool=True,
                    wide_k5=True,
                    max_seq_len=(1 << 20) + 14,
                ),
                expert_scratch=True,
                staged_final_bin=True,
            ),
        )
        for batch in (28, 32)
    )
    note = (
        "The FP32 paged-MQA producer stores a nonzero int32 in the last pitch word of "
        "an exceptional row. GVR uses its original sampling policy for exceptional inputs. "
        "The generation metadata supplies its radix indices workspace."
    )

    def supports(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        radix_aux_indices,
        *,
        wide_k5,
        counters_initialized=False,
        split_workspace=None,
        page_balanced_k5=False,
        staged_final_bin=False,
    ) -> bool:
        if logits.ndim != 2 or radix_aux_indices is None:
            return False
        rows, width = logits.shape
        pitch = logits.stride(0)
        return (
            logits.is_cuda
            and torch.cuda.get_device_capability(logits.device) == (10, 3)
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and (
                split_workspace is None
                or (
                    wide_k5
                    and split_workspace.dtype == torch.uint8
                    and split_workspace.ndim == 1
                    and split_workspace.is_contiguous()
                    and split_workspace.device == logits.device
                    and split_workspace.data_ptr() % 16 == 0
                )
            )
            and 120 <= rows <= 192
            and rows == 6 * kv_lens.numel()
            and next_n == 6
            and (1 << 20) <= max_seq_len <= width < pitch <= (1 << 21)
            and pitch % 4 == 0
            and logits.data_ptr() % 16 == 0
            and logits.storage_offset() + rows * pitch <= logits.untyped_storage().nbytes() // 4
            and kv_lens.ndim == 1
            and kv_lens.dtype == torch.int32
            and kv_lens.is_contiguous()
            and indices.shape == (rows, 2048)
            and indices.is_contiguous()
            and indices.data_ptr() % 16 == 0
            and indices.dtype == torch.int32
            and block_size == 64
            and block_table.dtype == torch.int32
            and block_table.ndim == 2
            and block_table.is_contiguous()
            and block_table.shape[0] >= len(kv_lens)
            and block_table.shape[1] > 0
            and radix_aux_indices.dtype == torch.int32
            and radix_aux_indices.is_contiguous()
            and radix_aux_indices.data_ptr() % 16 == 0
            and radix_aux_indices.numel() >= rows * 10 * 2048
            and (
                wide_k5 or (_legacy_fused_remap() and not _split_launch(logits, 2048, max_seq_len))
            )
            and all(
                t.device == logits.device
                for t in (kv_lens, indices, block_table, radix_aux_indices)
            )
        )

    def __call__(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        radix_aux_indices,
        *,
        wide_k5,
        counters_initialized=False,
        split_workspace=None,
        page_balanced_k5=False,
        staged_final_bin=False,
    ) -> None:
        from ...kernels.attention.guarded_paged_topk import guarded_paged_topk_into

        guarded_paged_topk_into(
            logits,
            kv_lens,
            indices,
            max_seq_len,
            block_table,
            block_size,
            stride_factor,
            layer_id,
            radix_aux_indices,
            wide_k5,
            counters_initialized,
            split_workspace,
            page_balanced_k5,
            staged_final_bin=staged_final_bin,
        )

    def is_valid(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        radix_aux_indices,
        *,
        wide_k5,
        counters_initialized=False,
        split_workspace=None,
        page_balanced_k5=False,
        staged_final_bin=False,
    ) -> None:
        assert self.supports(
            logits,
            kv_lens,
            indices,
            next_n,
            max_seq_len,
            block_table,
            block_size,
            stride_factor,
            layer_id,
            radix_aux_indices,
            wide_k5=wide_k5,
            counters_initialized=counters_initialized,
            split_workspace=split_workspace,
            page_balanced_k5=page_balanced_k5,
            staged_final_bin=staged_final_bin,
        ), "expected guarded SM103 six-token DEP decode tensors and a padded FP32 logits row"

    def reference(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        radix_aux_indices,
        *,
        wide_k5,
        counters_initialized=False,
        split_workspace=None,
        page_balanced_k5=False,
        staged_final_bin=False,
    ) -> None:
        """Stable finite-score top-k followed by ascending logical order and 64-bit physical mapping."""
        super().reference(
            logits,
            kv_lens,
            indices,
            next_n,
            max_seq_len,
            block_table,
            block_size,
            stride_factor,
            layer_id,
        )


guarded_paged_topk = GuardedPagedTopK()
