# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.prims_ts_dsa_sparse_mla import (
    PrimsTSDsaSparseMlaFmha,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.attention import (  # noqa: E501
    backend,
)
from tensorrt_llm.bindings import DataType


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_record_reader", [True, False], ids=["direct", "gather"])
def test_fp8rope_generation_dispatch(has_record_reader: bool) -> None:
    local_indices = torch.tensor([[0, 1]], dtype=torch.int32, device="cpu")
    global_indices = local_indices + 16
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            dtype=DataType.NVFP4, mla_kv_cache_layout="fp8rope", mla_kv_cache_residual_dim=128
        ),
        num_ctx_tokens=0,
        num_tokens=1,
        shared_topk_indices=local_indices,
        nvfp4_mla_fp8_scratch=None,
        nvfp4_mla_compact_indices=None,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        _cached_num_pool_tokens=32,
    )

    def allocate_buffers() -> None:
        metadata.nvfp4_mla_fp8_scratch = local_indices.new_empty(
            (1, 2, 576), dtype=torch.float8_e4m3fn
        )
        metadata.nvfp4_mla_compact_indices = torch.empty_like(local_indices)

    metadata.ensure_nvfp4_mla_generation_buffers = Mock(side_effect=allocate_buffers)
    libraries = [Mock(spec=PrimsTSDsaSparseMlaFmha)] if has_record_reader else []
    layer = SimpleNamespace(
        indexer=None,
        get_local_layer_idx=Mock(return_value=0),
        _fmha_manager=SimpleNamespace(fmha_libs=libraries),
        _remap_topk_to_global=Mock(return_value=global_indices),
        num_heads=64,
        head_dim=576,
        _nvfp4_mla_kv_scale_quant_orig=None,
    )
    params = SimpleNamespace(aux_kv_cache_pool_ptr=None)
    args = SimpleNamespace(
        attention_input_type=AttentionInputType.generation_only,
        sparse_runtime_params=params,
        sparse_backend_args=None,
    )

    with (
        patch.object(backend, "Nvfp4OwnerWorklist") as owner_worklist,
        patch.object(torch.ops.trtllm, "nvfp4_mla_kv_cache_gather") as gather,
    ):
        indices, offsets = backend.RubinDSATrtllmAttention.sparse_attn_predict(
            layer, None, None, metadata, args
        )

    assert offsets is None
    owner_worklist.assert_not_called()
    if has_record_reader:
        metadata.ensure_nvfp4_mla_generation_buffers.assert_not_called()
        gather.assert_not_called()
        assert indices is global_indices
        assert params.aux_kv_cache_pool_ptr is None
    else:
        metadata.ensure_nvfp4_mla_generation_buffers.assert_called_once_with()
        gather.assert_called_once()
        _, _, source, scratch, compact, _, _, residual_dim, _ = gather.call_args.args
        assert source is global_indices
        assert residual_dim == 128
        assert (
            params.aux_kv_cache_pool_ptr
            == scratch.data_ptr()
            == metadata.nvfp4_mla_fp8_scratch.data_ptr()
        )
        assert (
            indices.data_ptr()
            == compact.data_ptr()
            == metadata.nvfp4_mla_compact_indices.data_ptr()
        )
