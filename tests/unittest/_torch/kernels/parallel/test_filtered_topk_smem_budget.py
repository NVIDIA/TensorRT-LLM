# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-runnable unit tests for device-aware SMEM budgeting in filtered top-k kernels."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("CuTe DSL not available", allow_module_level=True)

import cutlass
import cutlass.cute as cute
import torch

from tensorrt_llm._torch.kernels.blackwell.top_k import (
    filtered_top_k_decode_varlen,
    filtered_top_k_prefill_varlen,
    filtered_top_k_varlen_util,
)
from tensorrt_llm._torch.kernels.blackwell.top_k.filtered_top_k_decode_varlen import (
    FilteredTopKKernelVarlenDecode,
)
from tensorrt_llm._torch.kernels.blackwell.top_k.filtered_top_k_prefill_varlen import (
    FilteredTopKKernelVarlenPrefill,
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
    monkeypatch.setattr(
        filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda device=None: _SM120_MAX_SMEM
    )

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
    monkeypatch.setattr(
        filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda device=None: _SM100_MAX_SMEM
    )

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
    monkeypatch.setattr(
        filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda device=None: _SM120_MAX_SMEM
    )

    with pytest.raises(ValueError, match="TRUNCATE overflow_policy requires top_k"):
        FilteredTopKKernelVarlenDecode(
            dtype=cutlass.Float32,
            max_num_cols=131072,
            top_k=10000,
            wide_fp32_rows=True,
            overflow_policy="TRUNCATE",
        )

    monkeypatch.setattr(
        filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda device=None: _SM100_MAX_SMEM
    )
    kernel = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=10000,
        wide_fp32_rows=True,
        overflow_policy="TRUNCATE",
    )
    assert kernel.filtered_topk_smem_input_size == 16384


def test_wrapper_cache_keys_separate_sm100_and_sm120_smem_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM100 and SM120 SMEM limits produce distinct compiled cache entries."""
    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    compiled_funcs = []

    def _fake_compile(func, *args, **kwargs):
        del args, kwargs
        compiled_funcs.append(func)
        return lambda *call_args, **call_kwargs: None

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(cute, "compile", _fake_compile)
    monkeypatch.setattr(filtered_top_k_decode_varlen, "_get_num_sms", lambda: 128)
    monkeypatch.setattr(filtered_top_k_decode_varlen, "compiled_filter_topk_dict", {})
    monkeypatch.setattr(filtered_top_k_prefill_varlen, "compiled_filter_topk_prefill_dict", {})

    input_values = real_empty((1, 131072), dtype=torch.float32)
    seq_lens = torch.tensor([131072], dtype=torch.int32)
    row_starts = torch.tensor([0], dtype=torch.int32)
    row_ends = torch.tensor([131072], dtype=torch.int32)

    current_limit = [_SM100_MAX_SMEM]
    monkeypatch.setattr(
        filtered_top_k_varlen_util,
        "_get_max_smem_per_block",
        lambda device=None: current_limit[0],
    )

    # 1. Single-CTA decode wrapper
    current_limit[0] = _SM100_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1
    )
    current_limit[0] = _SM120_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1
    )
    # Repeat SM120 call must hit cache (no extra compile)
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1
    )
    assert len(compiled_funcs) == 2
    assert len(filtered_top_k_decode_varlen.compiled_filter_topk_dict) == 2
    assert compiled_funcs[0].filtered_topk_smem_input_size == 16384
    assert compiled_funcs[1].filtered_topk_smem_input_size < 16384
    assert _estimate_total_smem_bytes(compiled_funcs[1]) <= _SM120_MAX_SMEM

    # 2. Single-pass multi-CTA decode wrapper
    compiled_funcs.clear()
    current_limit[0] = _SM100_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_single_pass_multi_cta_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1, cluster_size=2
    )
    current_limit[0] = _SM120_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_single_pass_multi_cta_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1, cluster_size=2
    )
    assert len(compiled_funcs) == 2
    assert compiled_funcs[0].max_smem_per_block == _SM100_MAX_SMEM
    assert compiled_funcs[1].max_smem_per_block == _SM120_MAX_SMEM
    assert _estimate_total_smem_bytes(compiled_funcs[1]) <= _SM120_MAX_SMEM

    # 3. 2-pass multi-CTA decode wrapper (2 kernels compiled per distinct limit)
    compiled_funcs.clear()
    current_limit[0] = _SM100_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_multi_cta_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1
    )
    current_limit[0] = _SM120_MAX_SMEM
    filtered_top_k_decode_varlen.cute_dsl_radix_filter_topk_multi_cta_wrapper(
        input_values, seq_lens, top_k=2048, next_n=1
    )
    assert len(compiled_funcs) == 4
    assert compiled_funcs[0].max_smem_per_block == _SM100_MAX_SMEM
    assert compiled_funcs[2].max_smem_per_block == _SM120_MAX_SMEM
    assert _estimate_total_smem_bytes(compiled_funcs[2]) <= _SM120_MAX_SMEM

    # 4. Prefill wrapper
    compiled_funcs.clear()
    current_limit[0] = _SM100_MAX_SMEM
    filtered_top_k_prefill_varlen.cute_dsl_topk_prefill_wrapper(
        input_values, row_starts, row_ends, top_k=2048
    )
    current_limit[0] = _SM120_MAX_SMEM
    filtered_top_k_prefill_varlen.cute_dsl_topk_prefill_wrapper(
        input_values, row_starts, row_ends, top_k=2048
    )
    filtered_top_k_prefill_varlen.cute_dsl_topk_prefill_wrapper(
        input_values, row_starts, row_ends, top_k=2048
    )
    assert len(compiled_funcs) == 2
    assert len(filtered_top_k_prefill_varlen.compiled_filter_topk_prefill_dict) == 2
    assert compiled_funcs[0].max_smem_per_block == _SM100_MAX_SMEM
    assert compiled_funcs[1].max_smem_per_block == _SM120_MAX_SMEM
    assert compiled_funcs[1].filtered_topk_smem_input_size < compiled_funcs[0].filtered_topk_smem_input_size


def test_sm120_occupancy_fallback_steps_down_blocks_per_sm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM120 steps blocks_per_sm down (4 -> 2 -> 1) instead of failing or hitting S == 0."""
    monkeypatch.setattr(
        filtered_top_k_varlen_util, "_get_max_smem_per_block", lambda device=None: _SM120_MAX_SMEM
    )

    # Prefill FP16 + TRUNCATE with top_k=8192: 4 blocks/SM leaves 2944 < 8192, steps down to 2.
    prefill_truncate = FilteredTopKKernelVarlenPrefill(
        dtype=cutlass.Float16,
        max_num_cols=16384,
        top_k=8192,
        cache_smem_values=False,
        overflow_policy="TRUNCATE",
    )
    assert prefill_truncate.blocks_per_sm == 2
    assert prefill_truncate.filtered_topk_smem_input_size >= 8192
    assert (
        _estimate_total_smem_bytes(prefill_truncate) * prefill_truncate.blocks_per_sm
        <= _SM120_MAX_SMEM
    )

    # Prefill FP32 + large top_k=6000: 4 blocks/SM would leave S == 0, steps down to 2.
    prefill_large_k = FilteredTopKKernelVarlenPrefill(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=6000,
        overflow_policy="REREAD",
    )
    assert prefill_large_k.blocks_per_sm == 2
    assert prefill_large_k.filtered_topk_smem_input_size > 0
    assert (
        _estimate_total_smem_bytes(prefill_large_k) * prefill_large_k.blocks_per_sm
        <= _SM120_MAX_SMEM
    )

    # Decode large_occupancy FP32 + top_k=12000: both 4 and 2 blocks/SM leave S == 0, steps to 1.
    decode_large_k = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=12000,
        large_occupancy=True,
        overflow_policy="REREAD",
    )
    assert decode_large_k.blocks_per_sm == 1
    assert decode_large_k.filtered_topk_smem_input_size > 0
    assert _estimate_total_smem_bytes(decode_large_k) <= _SM120_MAX_SMEM

    # Decode wide_fp32_rows large_occupancy (starts at 2) + TRUNCATE top_k=4096: steps 2 -> 1.
    decode_wide_truncate = FilteredTopKKernelVarlenDecode(
        dtype=cutlass.Float32,
        max_num_cols=131072,
        top_k=4096,
        wide_fp32_rows=True,
        large_occupancy=True,
        overflow_policy="TRUNCATE",
    )
    assert decode_wide_truncate.blocks_per_sm == 1
    assert decode_wide_truncate.filtered_topk_smem_input_size >= 4096
    assert _estimate_total_smem_bytes(decode_wide_truncate) <= _SM120_MAX_SMEM

    # Verify cute_dsl_topk_prefill_wrapper passes the stepped-down blocks_per_sm to cute.compile.
    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    seen_min_blocks = []

    def _fake_compile(func, *args, **kwargs):
        del func, args
        seen_min_blocks.append(kwargs.get("min_blocks_per_mp"))
        return lambda *call_args, **call_kwargs: None

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(cute, "compile", _fake_compile)
    monkeypatch.setattr(filtered_top_k_prefill_varlen, "compiled_filter_topk_prefill_dict", {})

    input_fp16 = real_empty((1, 16384), dtype=torch.float16)
    row_starts = torch.tensor([0], dtype=torch.int32)
    row_ends = torch.tensor([16384], dtype=torch.int32)
    filtered_top_k_prefill_varlen.cute_dsl_topk_prefill_wrapper(
        input_fp16, row_starts, row_ends, top_k=8192, overflow_policy="TRUNCATE"
    )
    assert seen_min_blocks == [2]


def test_get_max_smem_per_block_uses_explicit_device_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit torch.device('cuda:1') queries device 1 rather than current device 0."""
    queried_devices: list[int] = []
    props_by_device = {
        0: SimpleNamespace(shared_memory_per_block_optin=_SM100_MAX_SMEM),
        1: SimpleNamespace(shared_memory_per_block_optin=_SM120_MAX_SMEM),
    }

    def _fake_get_device_properties(device_idx: int) -> SimpleNamespace:
        queried_devices.append(device_idx)
        return props_by_device[device_idx]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_get_device_properties)

    filtered_top_k_varlen_util._query_max_smem_per_block.cache_clear()
    try:
        assert (
            filtered_top_k_varlen_util._get_max_smem_per_block(torch.device("cuda:1"))
            == _SM120_MAX_SMEM
        )
        # Repeat query on device 1 hits the per-device LRU cache.
        assert (
            filtered_top_k_varlen_util._get_max_smem_per_block(torch.device("cuda:1"))
            == _SM120_MAX_SMEM
        )
        # None and index-less torch.device("cuda") fall back to current_device() (0).
        assert filtered_top_k_varlen_util._get_max_smem_per_block(None) == _SM100_MAX_SMEM
        assert (
            filtered_top_k_varlen_util._get_max_smem_per_block(torch.device("cuda"))
            == _SM100_MAX_SMEM
        )
        assert queried_devices == [1, 0]
    finally:
        filtered_top_k_varlen_util._query_max_smem_per_block.cache_clear()
