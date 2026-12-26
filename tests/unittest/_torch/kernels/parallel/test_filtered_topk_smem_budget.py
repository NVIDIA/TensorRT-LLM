# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-runnable unit tests for device-aware SMEM budgeting in filtered top-k kernels."""

import pytest

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("CuTe DSL not available", allow_module_level=True)

import cutlass

from tensorrt_llm._torch.kernels.blackwell.top_k import filtered_top_k_varlen_util
from tensorrt_llm._torch.kernels.blackwell.top_k.filtered_top_k_decode_varlen import (
    FilteredTopKKernelVarlenDecode,
)

pytestmark = pytest.mark.cpu_only

_SM120_MAX_SMEM = 101376
_SM100_MAX_SMEM = 232448


def _estimate_total_smem_bytes(kernel: FilteredTopKKernelVarlenDecode) -> int:
    idx_sz = 2 if kernel.index_type == cutlass.Uint16 else 4
    slot_sz = idx_sz + (kernel.ordered_type.width // 8 if kernel.cache_smem_values else 0)
    candidate_bytes = (
        kernel.num_buffer_smem_input_idx * kernel.filtered_topk_smem_input_size * slot_sz
    )
    return kernel._estimate_fixed_smem_bytes(idx_sz) + candidate_bytes


def test_sm120_caps_smem_budget_for_wide_rows_and_cached_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda: _SM120_MAX_SMEM)

    wide_single = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=2048,
        wide_fp32_rows=True,
        large_occupancy=False,
    )
    assert wide_single.key_cache_vectors == 16384
    assert wide_single.filtered_topk_smem_input_size == 9200
    assert _estimate_total_smem_bytes(wide_single) <= _SM120_MAX_SMEM

    wide_occ = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=2048,
        wide_fp32_rows=True,
        large_occupancy=True,
    )
    assert wide_occ.blocks_per_sm == 2
    assert _estimate_total_smem_bytes(wide_occ) * wide_occ.blocks_per_sm <= _SM120_MAX_SMEM

    cached_vals = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=2048,
        cache_smem_values=True,
        large_occupancy=False,
    )
    assert cached_vals.filtered_topk_smem_input_size == 5632
    assert _estimate_total_smem_bytes(cached_vals) <= _SM120_MAX_SMEM


def test_sm100_preserves_128kb_candidate_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda: _SM100_MAX_SMEM)

    wide_single = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=2048,
        wide_fp32_rows=True,
        large_occupancy=False,
    )
    assert wide_single.filtered_topk_smem_input_size == 16384

    cached_vals = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=2048,
        cache_smem_values=True,
        large_occupancy=False,
    )
    assert cached_vals.filtered_topk_smem_input_size == 8192


def test_truncate_rejects_top_k_exceeding_sm120_capped_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda: _SM120_MAX_SMEM)

    with pytest.raises(ValueError, match="TRUNCATE overflow_policy requires top_k"):
        FilteredTopKKernelVarlenDecode(
            dtype=cutlass.Float32,
            max_num_cols=131072,
            top_k=10000,
            wide_fp32_rows=True,
            overflow_policy="TRUNCATE",
        )

    monkeypatch.setattr(filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda: _SM100_MAX_SMEM)
    kernel = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=10000,
        wide_fp32_rows=True,
        overflow_policy="TRUNCATE",
    )
    assert kernel.filtered_topk_smem_input_size == 16384
