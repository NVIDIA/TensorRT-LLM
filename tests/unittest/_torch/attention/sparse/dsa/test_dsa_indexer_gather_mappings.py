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
"""Unit tests for Indexer.recompute_context_kv_gather_mappings."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
    Indexer,
    IndexerParams,
    _compute_slot_mappings,
)


def _make_metadata_and_params(
    *,
    kv_lens: list[int],
    cached_kv_tokens: list[int],
    tokens_per_block: int = 32,
    head_dim: int = 128,
    quant_block_size: int = 128,
    data_bytes_per_token: int | None = None,
    compress_ratio: int = 1,
    block_offsets_device: str = "cpu",
    skip_indexer_for_ctx_reqs: bool = False,
    enable_context_mla_with_cached_kv: bool = True,
) -> tuple[SimpleNamespace, IndexerParams, torch.Tensor]:
    num_contexts = len(kv_lens)
    max_blocks = max(((max(kv_lens, default=0) + tokens_per_block - 1) // tokens_per_block), 1)
    host_offsets = torch.arange(
        max(num_contexts, 1) * max_blocks, dtype=torch.int32, device="cpu"
    ).reshape(max(num_contexts, 1), max_blocks)
    # Permute block IDs so slot lookup exercises non-identity mappings.
    host_offsets = (host_offsets * 7 + 3) % 1024

    block_offsets = host_offsets.to(block_offsets_device)
    # Poison the host table so tests fail if the implementation reads it instead
    # of indexer_k_cache_block_offsets.
    poisoned_host_offsets = torch.full_like(host_offsets, -1)

    sentinel_fp8 = torch.tensor([11, 22], dtype=torch.int64)
    sentinel_scale = torch.tensor([33, 44], dtype=torch.int64)
    metadata = SimpleNamespace(
        enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
        skip_indexer_for_ctx_reqs=skip_indexer_for_ctx_reqs,
        host_indexer_k_cache_block_offsets=poisoned_host_offsets,
        indexer_k_cache_block_offsets=block_offsets,
        slot_mapping_fp8=sentinel_fp8,
        slot_mapping_scale=sentinel_scale,
        slot_mapping_fp8_fullkv=None,
        slot_mapping_scale_fullkv=None,
    )
    num_past_tokens = [c * compress_ratio for c in cached_kv_tokens]
    seq_lens_list = [(k - c) * compress_ratio for k, c in zip(kv_lens, cached_kv_tokens)]
    params = IndexerParams(
        num_contexts=num_contexts,
        num_generations=0,
        num_ctx_tokens=sum(seq_lens_list),
        head_dim=head_dim,
        quant_block_size=quant_block_size,
        tokens_per_block=tokens_per_block,
        compress_ratio=compress_ratio,
        request_ids=list(range(num_contexts)),
        num_past_tokens=num_past_tokens,
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32, device="cpu"),
        data_bytes_per_token=data_bytes_per_token,
    )
    return metadata, params, host_offsets


def _reference_cpu_mappings(
    host_offsets: torch.Tensor, params: IndexerParams
) -> tuple[torch.Tensor, torch.Tensor]:
    total_kv_per_request = params.kv_lens[: params.num_contexts]
    total_kv_len = int(total_kv_per_request.sum().item())
    req_indices = torch.repeat_interleave(
        torch.arange(params.num_contexts, dtype=torch.int64), total_kv_per_request
    )
    cu_kv = torch.zeros(params.num_contexts + 1, dtype=torch.int64)
    cu_kv[1:] = total_kv_per_request.to(torch.int64).cumsum(0)
    kv_positions = torch.arange(total_kv_len, dtype=torch.int64) - cu_kv[:-1].repeat_interleave(
        total_kv_per_request
    )
    return _compute_slot_mappings(
        kv_positions,
        host_offsets,
        req_indices,
        params.head_dim,
        params.tokens_per_block,
        params.quant_block_size,
        data_bytes_per_token=params.data_bytes_per_token,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kv_lens",
    [
        [64],
        [0, 0, 64],
        [32, 0, 96],
        [64, 0, 0],
        [17, 65, 33],
        [16 if i % 4 else 0 for i in range(64)],
    ],
)
@pytest.mark.parametrize("data_bytes_per_token", [None, 64])
def test_recompute_context_kv_gather_mappings_cpu(
    kv_lens: list[int], data_bytes_per_token: int | None
) -> None:
    cached = [min(k, 16) for k in kv_lens]
    metadata, params, host_offsets = _make_metadata_and_params(
        kv_lens=kv_lens,
        cached_kv_tokens=cached,
        data_bytes_per_token=data_bytes_per_token,
        block_offsets_device="cpu",
    )
    Indexer.recompute_context_kv_gather_mappings(metadata, params)
    ref_fp8, ref_scale = _reference_cpu_mappings(host_offsets, params)
    assert metadata.slot_mapping_fp8_fullkv.device.type == "cpu"
    assert metadata.slot_mapping_scale_fullkv.device.type == "cpu"
    assert metadata.slot_mapping_fp8_fullkv.dtype == torch.int64
    assert metadata.slot_mapping_scale_fullkv.dtype == torch.int64
    assert torch.equal(metadata.slot_mapping_fp8_fullkv, ref_fp8)
    assert torch.equal(metadata.slot_mapping_scale_fullkv, ref_scale)


@pytest.mark.cpu_only
def test_recompute_context_kv_gather_mappings_edge_early_returns() -> None:
    # Decode-only or draft capture leaves fullkv unset when num_contexts is zero.
    meta_dec, params_dec, _ = _make_metadata_and_params(kv_lens=[], cached_kv_tokens=[])
    Indexer.recompute_context_kv_gather_mappings(meta_dec, params_dec)
    assert meta_dec.slot_mapping_fp8_fullkv is None
    assert meta_dec.slot_mapping_scale_fullkv is None

    # Zero total KV length aliases the regular slot mappings.
    meta_zero, params_zero, _ = _make_metadata_and_params(
        kv_lens=[0, 0], cached_kv_tokens=[0, 0], compress_ratio=2
    )
    Indexer.recompute_context_kv_gather_mappings(meta_zero, params_zero)
    assert meta_zero.slot_mapping_fp8_fullkv is meta_zero.slot_mapping_fp8
    assert meta_zero.slot_mapping_scale_fullkv is meta_zero.slot_mapping_scale

    # Uncompressed contexts with zero cached tokens alias the regular slot mappings.
    meta_nocache, params_nocache, _ = _make_metadata_and_params(
        kv_lens=[64, 32], cached_kv_tokens=[0, 0], compress_ratio=1
    )
    Indexer.recompute_context_kv_gather_mappings(meta_nocache, params_nocache)
    assert meta_nocache.slot_mapping_fp8_fullkv is meta_nocache.slot_mapping_fp8
    assert meta_nocache.slot_mapping_scale_fullkv is meta_nocache.slot_mapping_scale

    # Disabled cached-KV MLA and skipped context indexer alias the regular slot mappings.
    meta_disabled, params_disabled, _ = _make_metadata_and_params(
        kv_lens=[64], cached_kv_tokens=[16], enable_context_mla_with_cached_kv=False
    )
    Indexer.recompute_context_kv_gather_mappings(meta_disabled, params_disabled)
    assert meta_disabled.slot_mapping_fp8_fullkv is meta_disabled.slot_mapping_fp8
    assert meta_disabled.slot_mapping_scale_fullkv is meta_disabled.slot_mapping_scale

    meta_skip, params_skip, _ = _make_metadata_and_params(
        kv_lens=[64], cached_kv_tokens=[16], skip_indexer_for_ctx_reqs=True
    )
    Indexer.recompute_context_kv_gather_mappings(meta_skip, params_skip)
    assert meta_skip.slot_mapping_fp8_fullkv is meta_skip.slot_mapping_fp8
    assert meta_skip.slot_mapping_scale_fullkv is meta_skip.slot_mapping_scale


@pytest.mark.parametrize(
    "kv_lens",
    [
        [128],
        [64, 0, 192, 33],
        [32 if i % 3 else 0 for i in range(64)],
    ],
)
@pytest.mark.parametrize("data_bytes_per_token", [None, 64])
def test_recompute_context_kv_gather_mappings_gpu_matches_cpu(
    kv_lens: list[int], data_bytes_per_token: int | None
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    cached = [min(k, 32) for k in kv_lens]
    metadata, params, host_offsets = _make_metadata_and_params(
        kv_lens=kv_lens,
        cached_kv_tokens=cached,
        data_bytes_per_token=data_bytes_per_token,
        block_offsets_device="cuda",
    )
    Indexer.recompute_context_kv_gather_mappings(metadata, params)
    ref_fp8, ref_scale = _reference_cpu_mappings(host_offsets, params)

    assert metadata.slot_mapping_fp8_fullkv.is_cuda
    assert metadata.slot_mapping_scale_fullkv.is_cuda
    assert metadata.slot_mapping_fp8_fullkv.dtype == torch.int64
    assert metadata.slot_mapping_scale_fullkv.dtype == torch.int64
    assert torch.equal(metadata.slot_mapping_fp8_fullkv.cpu(), ref_fp8)
    assert torch.equal(metadata.slot_mapping_scale_fullkv.cpu(), ref_scale)
