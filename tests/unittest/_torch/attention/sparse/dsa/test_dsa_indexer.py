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
"""
Test suite for DeepGEMM indexer kernels and some related utilities.

This file tests:
1. fp8_mqa_logits operation from the DeepGEMM library
2. fp8_paged_mqa_logits operation with paged KV cache
3. compute_cu_seqlen_kv_bounds utility for batched causal attention
4. prepare/restore attention metadata for draft replay
"""

import builtins
import functools
import os
import random
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch

from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa import (
    DSABackendForwardArgs,
    DSACacheManager,
    DSACacheManagerV2,
    DSATrtllmAttention,
    DSAtrtllmAttentionMetadata,
    Indexer,
    _effective_compress_ratio_divisor,
    _select_indexer_compress_ratio,
    compute_cu_seqlen_kv_bounds_with_cache,
    group_prefill_requests_by_logits_budget,
    plan_mla_chunked_prefill_chunks,
    split_prefill_chunks,
    transform_local_topk_and_prepare_pool_view,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa import backend as dsa_backend
from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as dsa_indexer
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
    _resolve_fp8_ds_mla_head_dim,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
    transform_local_topk_and_prepare_pool_view_grouped,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
    use_cute_dsl_paged_mqa_logits as resolve_cute_dsl_paged_mqa_logits,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAParams
from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import (
    DSAVanillaAttention,
    DSAVanillaIndexer,
)
from tensorrt_llm._torch.attention.backends.sparse.params import use_self_sampling_gvr
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation
from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import PageIndexMode, Role
from tensorrt_llm._torch.speculative.interface import (
    prepare_attn_metadata_for_draft_replay,
    restore_attn_metadata_after_draft_replay,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig as BindingKvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.deep_gemm import fp8_paged_mqa_logits
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils import fp8_utils

__extra_import_path__ = ["..", "~/tests/unittest"]

from utils.util import (
    DeviceSleepCtl,
    check_accuracy,
    device_sleep,
    skip_pre_blackwell,
    skip_pre_hopper,
)

from ._indexer_reference import mqa_logits, paged_mqa_logits


def has_deep_gemm():
    """Return True if the DeepGEMM library is available."""
    try:
        return deep_gemm is not None
    except Exception:
        return False


@pytest.mark.cpu_only
def test_fp8_ds_mla_layout_resolves_shared_inline_scale_module():
    enabled, storage_head_dim = _resolve_fp8_ds_mla_head_dim(
        KvCacheConfig(dtype="fp8_ds_mla"),
        tokens_per_block=64,
        head_dim=576,
        dtype=DataType.BF16,
    )

    assert enabled is True
    assert storage_head_dim == 328


@pytest.mark.cpu_only
def test_fp8_ds_mla_layout_treats_binding_config_as_auto():
    enabled, storage_head_dim = _resolve_fp8_ds_mla_head_dim(
        BindingKvCacheConfig(),
        tokens_per_block=64,
        head_dim=576,
        dtype=DataType.BF16,
    )

    assert enabled is False
    assert storage_head_dim == 576


def _set_torch_top_k(indexer: Indexer) -> None:
    indexer.top_k = TopK(
        indexer.index_topk,
        prefill_implementation=TopKImplementation.TORCH,
        decode_implementation=TopKImplementation.TORCH,
        compress_ratio=indexer.compress_ratio,
    )


@pytest.mark.cpu_only
def test_vanilla_indexer_q_projection_supports_fp8_qdq_weight():
    qr = torch.tensor([[0.25, -0.5, 0.75, -1.0]], dtype=torch.float32)
    input_scale = torch.tensor(0.125)
    weight_scale = torch.tensor(0.25)
    weight = torch.tensor([[1.0, -2.0, 3.0, -4.0], [4.0, 3.0, -2.0, -1.0]], dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=input_scale,
        force_dynamic_quantization=False,
        in_features=4,
        out_features=2,
    )

    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    qdq_qr = DSAVanillaIndexer._qdq_fp8(qr, input_scale)
    expected = torch.nn.functional.linear(qdq_qr, weight.float() * weight_scale)
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_vanilla_indexer_q_projection_uses_linear_dtype_for_prequantized_input():
    input_scale = torch.tensor(0.125)
    qr = torch.tensor([[2.0, -4.0, 6.0, -8.0]], dtype=torch.float8_e4m3fn)
    weight_scale = torch.tensor(0.25)
    weight = torch.tensor(
        [[1.0, -2.0, 3.0, -4.0], [4.0, 3.0, -2.0, -1.0]],
        dtype=torch.float8_e4m3fn,
    )
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=input_scale,
        force_dynamic_quantization=False,
        in_features=4,
        out_features=2,
        dtype=torch.bfloat16,
    )

    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    expected = torch.nn.functional.linear(
        (qr.float() * input_scale).to(torch.bfloat16),
        (weight.float() * weight_scale).to(torch.bfloat16),
    )
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm_version,use_cute_dsl,disable_deep_gemm,rubin_available,int32_scale,expected_ue8m0",
    [
        (90, False, False, True, False, False),
        (100, False, False, True, False, True),
        (100, True, False, True, False, False),
        (100, False, True, True, False, False),
        (103, False, False, True, False, True),
        (103, True, False, True, False, False),
        (107, False, False, True, False, True),
        (107, True, False, True, False, True),
        (107, False, True, True, False, True),
        (107, True, False, False, False, False),
        (120, False, False, True, False, True),
        (90, False, False, True, True, True),
    ],
)
def test_vanilla_indexer_q_projection_supports_fp8_block_weight(
    monkeypatch,
    sm_version,
    use_cute_dsl,
    disable_deep_gemm,
    rubin_available,
    int32_scale,
    expected_ue8m0,
):
    import tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend as vanilla_mod
    import tensorrt_llm._torch.modules.linear as linear_mod
    from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

    monkeypatch.setattr(
        vanilla_mod,
        "get_sm_version",
        lambda: sm_version,
    )
    monkeypatch.setattr(
        linear_mod,
        "get_sm_version",
        lambda: sm_version,
    )
    monkeypatch.setattr(linear_mod, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", rubin_available)
    # Pick an amax where amax / 448.0 is not a power of two so UE8M0 vs
    # float32 activation scales produce distinct QDQ values. The range is
    # asymmetric so quantization errors do not cancel in the all-ones projection.
    qr = torch.linspace(-120.0, 300.0, 128, dtype=torch.bfloat16).reshape(1, 128)
    weight = torch.ones(129, 128, dtype=torch.float8_e4m3fn)
    raw_weight_scale = torch.tensor([[0.25], [0.5]], dtype=torch.float32)
    weight_scale = (
        transform_sf_into_required_layout(
            raw_weight_scale,
            mn=129,
            k=128,
            recipe=(1, 128, 128),
            is_sfa=False,
        )
        if int32_scale
        else raw_weight_scale
    )
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=torch.tensor(1.0),
        force_dynamic_quantization=False,
        in_features=128,
        out_features=129,
        dtype=torch.bfloat16,
        use_cute_dsl_blockscaling_mm=use_cute_dsl,
        disable_deep_gemm=disable_deep_gemm,
    )

    assert DSAVanillaIndexer._fp8_block_scales_uses_ue8m0(linear) is expected_ue8m0
    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    qdq_qr = DSAVanillaIndexer._qdq_fp8_blocks(qr, use_ue8m0=expected_ue8m0)
    other_qdq_qr = DSAVanillaIndexer._qdq_fp8_blocks(qr, use_ue8m0=not expected_ue8m0)
    assert not torch.equal(qdq_qr, other_qdq_qr)
    expanded_scale = raw_weight_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    expected = torch.nn.functional.linear(
        qdq_qr.to(torch.bfloat16),
        (weight.float() * expanded_scale[:129, :128]).to(torch.bfloat16),
    )
    torch.testing.assert_close(actual, expected)


@skip_pre_hopper
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_vanilla_indexer_fp8_block_qdq_matches_native_quantizer(monkeypatch, use_ue8m0):
    num_tokens = 4
    in_features = 256
    out_features = 129
    num_blocks = in_features // 128
    torch.manual_seed(0)
    # Rows span several magnitudes so block scales cover small, unit, and
    # large amax values in both scale formats.
    row_scales = torch.tensor([[1e-3], [1.0], [30.0], [300.0]])
    qr = (torch.randn(num_tokens, in_features) * row_scales).to(torch.bfloat16)

    q_fp8, activation_scales = torch.ops.trtllm.fp8_quantize_1x128(qr.cuda(), use_ue8m0=use_ue8m0)
    # fp8_quantize_1x128 stores scales block-major as [num_blocks, M padded to
    # 4]; M == 4 keeps that layout identical on SM90 and SM100.
    native_scales = activation_scales.reshape(-1)[: num_blocks * num_tokens]
    native_scales = native_scales.view(num_blocks, num_tokens).T
    native_qdq_qr = (
        (q_fp8.float().view(num_tokens, num_blocks, 128) * native_scales.unsqueeze(-1))
        .reshape(num_tokens, in_features)
        .to(qr.dtype)
        .cpu()
    )

    # Compare QDQ values directly so the projection cannot hide a mismatch.
    vanilla_qdq_qr = DSAVanillaIndexer._qdq_fp8_blocks(qr, use_ue8m0=use_ue8m0)
    if use_ue8m0:
        torch.testing.assert_close(vanilla_qdq_qr, native_qdq_qr, atol=0, rtol=0)
    else:
        # The kernel is built with --use_fast_math, so its float32 448 / amax
        # and reciprocal can differ from IEEE division by one ulp. Compare E4M3
        # codes and allow only rare moves to an adjacent code.
        vanilla_codes = (
            (
                vanilla_qdq_qr.float().view(num_tokens, num_blocks, 128)
                / native_scales.cpu().unsqueeze(-1)
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .int()
        )
        native_codes = q_fp8.cpu().view(num_tokens, num_blocks, 128).view(torch.uint8).int()
        code_diff = (vanilla_codes - native_codes).abs()
        assert code_diff.max().item() <= 1
        assert (code_diff != 0).float().mean().item() <= 0.01

    monkeypatch.setattr(
        DSAVanillaIndexer,
        "_fp8_block_scales_uses_ue8m0",
        staticmethod(lambda linear: use_ue8m0),
    )
    weight = torch.randn(out_features, in_features).to(torch.float8_e4m3fn)
    weight_scale = torch.tensor([[0.25, 0.125], [0.5, 1.0]], dtype=torch.float32)
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=torch.tensor(1.0),
        force_dynamic_quantization=False,
        in_features=in_features,
        out_features=out_features,
        dtype=torch.bfloat16,
    )

    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    # The QDQ input is pinned to the native quantizer above, so the projection
    # check covers how _wq_projection_reference applies it and the weight scales.
    expanded_scale = weight_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    expected = torch.nn.functional.linear(
        vanilla_qdq_qr,
        (weight.float() * expanded_scale[:out_features, :in_features]).to(torch.bfloat16),
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_vanilla_weighted_relu_scores_query_tiling_matches_single_pass():
    torch.manual_seed(0)
    num_queries = DSAVanillaIndexer._SCORE_QUERY_TILE * 2 + 17
    num_keys = 37
    num_heads = 4
    head_dim = 8
    q = torch.randn(num_queries, num_heads, head_dim, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k = torch.randn(num_keys, head_dim, dtype=torch.float32)
    weights = torch.randn(num_queries, num_heads, dtype=torch.float32)
    mask = torch.tril(torch.ones(num_queries, num_keys, dtype=torch.bool), diagonal=3)

    actual = DSAVanillaIndexer.weighted_relu_scores(q, k, weights, mask)

    scores = torch.matmul(q.float().transpose(0, 1), k.float().T)
    scores = torch.where(mask.unsqueeze(0), scores, scores.new_zeros(())).relu()
    expected = (weights.T.unsqueeze(-1) * scores).sum(dim=0)
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_vanilla_indexer_q_projection_supports_nvfp4_weight():
    in_features = 16
    out_features = 2
    packed_weight = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]] * out_features,
        dtype=torch.uint8,
    )
    linear_scales = torch.tensor([[1.0], [2.0]], dtype=torch.float8_e4m3fn).view(torch.uint8)
    interleaved_scales = torch.zeros(128 * 4, dtype=torch.uint8)
    interleaved_scales[0] = linear_scales[0, 0]
    interleaved_scales[16] = linear_scales[1, 0]
    weight_scale_2 = torch.tensor(0.5)
    linear = SimpleNamespace(
        weight=packed_weight,
        weight_scale=interleaved_scales,
        weight_scale_2=weight_scale_2,
        input_scale=None,
        force_dynamic_quantization=False,
        pre_quant_scale=None,
        quant_method=SimpleNamespace(quantizes_nvfp4_activations=False),
        scaling_vector_size=16,
        in_features=in_features,
        out_features=out_features,
    )
    qr = torch.arange(in_features, dtype=torch.float32).reshape(1, -1) / in_features

    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    real_scales = linear_scales.view(torch.float8_e4m3fn).float() * weight_scale_2
    dequant_weight = DSAVanillaIndexer.dequantize_fp4(packed_weight, real_scales, gran_k=16)
    expected = torch.nn.functional.linear(qr, dequant_weight)
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_vanilla_nvfp4_activation_qdq_matches_rne_and_satfinite():
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    actual_codes = DSAVanillaIndexer._to_e2m1_rne(midpoints)
    expected_codes = torch.tensor([0, 2, 2, 4, 4, 6, 6], dtype=torch.int8)
    torch.testing.assert_close(actual_codes, expected_codes)

    e4m3_values = torch.tensor([1.0625, 1.1875, 448.0, 449.0, 500.0])
    actual_scales = DSAVanillaIndexer._round_to_e4m3_rne_satfinite(e4m3_values)
    torch.testing.assert_close(actual_scales, torch.tensor([1.0, 1.25, 448.0, 448.0, 448.0]))


@pytest.mark.cpu_only
def test_vanilla_indexer_q_projection_supports_nvfp4_activation_qdq():
    in_features = 16
    packed_weight = torch.full((1, in_features // 2), 0x22, dtype=torch.uint8)
    linear_scale = torch.tensor([[1.0]], dtype=torch.float8_e4m3fn).view(torch.uint8)
    interleaved_scales = torch.zeros(128 * 4, dtype=torch.uint8)
    interleaved_scales[0] = linear_scale[0, 0]
    linear = SimpleNamespace(
        weight=packed_weight,
        weight_scale=interleaved_scales,
        weight_scale_2=torch.tensor(1.0),
        input_scale=torch.tensor(1.0),
        force_dynamic_quantization=False,
        pre_quant_scale=None,
        quant_method=SimpleNamespace(quantizes_nvfp4_activations=True),
        scaling_vector_size=16,
        in_features=in_features,
        out_features=1,
    )
    qr = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 2], dtype=torch.float32)

    actual = DSAVanillaIndexer._wq_projection_reference(qr, linear)

    # The RNE E2M1 values sum to 20 per eight inputs; the dequantized weight
    # is all ones, so two repetitions produce 40.
    torch.testing.assert_close(actual, torch.tensor([[40.0]]))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "use_fp8_ds_mla,skip_rope,expected_rope_calls,expected_append",
    [
        pytest.param(False, False, 0, False, id="regular-rope-already-appended"),
        pytest.param(False, True, 0, True, id="regular-pre-rotated"),
        pytest.param(True, False, 1, True, id="fp8-ds-mla-deferred-rope"),
        pytest.param(True, True, 0, True, id="fp8-ds-mla-pre-rotated"),
    ],
)
def test_vanilla_generation_forward_respects_rope_and_cache_ownership(
    use_fp8_ds_mla,
    skip_rope,
    expected_rope_calls,
    expected_append,
):
    attention = DSAVanillaAttention.__new__(DSAVanillaAttention)
    attention.layer_idx = 0

    q = torch.empty(1, 1)
    latent_cache = torch.empty(1, 1)
    q_pe = torch.empty(1, 1)
    topk = torch.tensor([[0]], dtype=torch.int32)
    metadata = SimpleNamespace(
        multi_item_part_lens=None,
        kv_cache_manager=SimpleNamespace(
            use_fp8_ds_mla=use_fp8_ds_mla,
            layer_offsets={0: 0},
        ),
        num_contexts=0,
        num_seqs=1,
        num_ctx_tokens=0,
        num_tokens=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([4], dtype=torch.int32),
    )
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        latent_cache=latent_cache,
        q_pe=q_pe,
        skip_mla_rope_generation=skip_rope,
        sparse_backend_args=DSABackendForwardArgs(topk_indices=topk),
    )
    params = forward_args.sparse_runtime_params
    params.sparse_attn_offsets = torch.tensor([0, 1], dtype=torch.int32)
    global_topk = torch.tensor([[64]], dtype=torch.int32)
    expected = torch.empty(1, 1)

    with (
        patch.object(attention, "_apply_mla_rope") as apply_rope,
        patch.object(attention, "_select_local_topk", return_value=topk) as select_local_topk,
        patch.object(
            attention, "_local_topk_to_global", return_value=global_topk
        ) as local_topk_to_global,
        patch.object(attention, "_forward_sparse", return_value=expected) as forward_sparse,
    ):
        actual = attention.forward(
            q,
            None,
            None,
            metadata,
            forward_args=forward_args,
        )

    assert actual is expected
    assert forward_args.sparse_runtime_params is params
    torch.testing.assert_close(params.sparse_attn_indices, global_topk)
    assert params.sparse_attn_offsets is None
    assert forward_sparse.call_args.args[3] is topk
    assert apply_rope.call_count == expected_rope_calls
    if expected_rope_calls:
        # The single generation token follows three cached tokens.
        torch.testing.assert_close(
            apply_rope.call_args.args[3], torch.tensor([3], dtype=torch.int32)
        )
    assert forward_sparse.call_args.kwargs["append_cache"] is expected_append
    select_local_topk.assert_called_once_with(q, None, metadata, forward_args)
    local_topk_to_global.assert_called_once_with(topk, metadata, 0, True)


@pytest.mark.cpu_only
def test_vanilla_fp4_cache_write_preserves_packed_scale_bytes():
    indexer = DSAVanillaIndexer.__new__(DSAVanillaIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.layer_idx = 0
    indexer.head_dim = 4
    indexer.use_fp4 = True
    cache = torch.zeros(32, dtype=torch.uint8)
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer_idx: cache),
        slot_mapping_fp8=torch.tensor([0, 2], dtype=torch.int64),
        slot_mapping_scale=torch.tensor([8, 12], dtype=torch.int64),
    )
    packed_k = torch.tensor([[0x21, 0x43], [0x65, 0x07]], dtype=torch.uint8)
    packed_scale = torch.tensor([[0x04030201], [0x08070605]], dtype=torch.int32)

    indexer._update_k_cache(
        packed_k,
        packed_scale,
        metadata,
    )

    torch.testing.assert_close(cache[:4], packed_k.flatten())
    torch.testing.assert_close(cache[8:16], packed_scale.view(torch.uint8).flatten())


@pytest.mark.cpu_only
def test_vanilla_local_topk_uses_trtllm_pool_coordinates():
    attention = DSAVanillaAttention.__new__(DSAVanillaAttention)
    attention.layer_idx = 1
    metadata = SimpleNamespace(
        multi_item_part_lens=None,
        kv_cache_manager=SimpleNamespace(
            layer_offsets={1: 1},
            get_primary_pool_page_index_params=lambda layer_idx: (2, layer_idx),
        ),
        _ensure_pool_view_cached=Mock(),
        _cached_tokens_per_block=64,
        _cached_block_table_ctx=torch.tensor([[3, 7], [5, 9]], dtype=torch.int32),
        _cached_block_table_gen=None,
        _cached_req_idx_ctx=torch.tensor([0, 1], dtype=torch.int32),
        _cached_req_idx_gen=None,
    )
    local_topk = torch.tensor([[0, 65, -1], [63, 64, 130]], dtype=torch.int32)

    args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        latent_cache=torch.empty(2, 1),
        skip_mla_rope_generation=True,
        sparse_backend_args=DSABackendForwardArgs(topk_indices=local_topk),
    )
    params = args.sparse_runtime_params
    params.sparse_attn_offsets = torch.tensor([0, 3, 6], dtype=torch.int32)
    with patch.object(attention, "_forward_sparse") as forward_sparse:
        attention.forward(torch.empty(2, 1), None, None, metadata, forward_args=args)

    expected = torch.tensor([[448, 961, -1], [767, 1216, -1]], dtype=torch.int32)
    assert forward_sparse.call_args.args[3] is local_topk
    assert args.sparse_runtime_params is params
    torch.testing.assert_close(params.sparse_attn_indices, expected)
    assert params.sparse_attn_offsets is None
    metadata._ensure_pool_view_cached.assert_called_once_with(local_layer_idx=1)


@pytest.mark.cpu_only
def test_vanilla_indexer_skips_negative_unowned_slot_mappings():
    """Unowned Helix tokens carry -1 slot mappings and must leave the Vanilla K cache untouched."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import DSAVanillaIndexer

    # Case 1: FP8 mixed unowned (-1) and owned rows.
    indexer = object.__new__(DSAVanillaIndexer)
    indexer.layer_idx = 0
    indexer.head_dim = 8
    indexer.use_fp4 = False
    cache = torch.full((64,), 0x5A, dtype=torch.uint8)
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda _idx: cache),
        slot_mapping_fp8=torch.tensor([-1, 16], dtype=torch.int64),
        slot_mapping_scale=torch.tensor([-1, 32], dtype=torch.int64),
    )
    k_fp8 = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18]], dtype=torch.uint8
    )
    k_scale = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
    indexer._update_k_cache(k_fp8, k_scale, metadata)
    assert torch.all(cache[:16] == 0x5A)
    assert cache[16:24].tolist() == [11, 12, 13, 14, 15, 16, 17, 18]
    assert torch.all(cache[24:32] == 0x5A)
    assert (
        cache[32:36].tolist() == torch.tensor([2.0], dtype=torch.float32).view(torch.uint8).tolist()
    )
    assert torch.all(cache[36:] == 0x5A)

    # Case 2: All-invalid (-1) rows must be a complete no-op.
    cache_all_invalid = torch.full((64,), 0x3C, dtype=torch.uint8)
    md_invalid = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            get_indexer_k_cache_buffers=lambda _idx: cache_all_invalid
        ),
        slot_mapping_fp8=torch.tensor([-1, -1], dtype=torch.int64),
        slot_mapping_scale=torch.tensor([-1, -1], dtype=torch.int64),
    )
    indexer._update_k_cache(k_fp8, k_scale, md_invalid)
    assert torch.all(cache_all_invalid == 0x3C)

    # Case 3: FP4 packed data + packed UE8M0 scale with mixed unowned (-1) and owned rows.
    indexer_fp4 = object.__new__(DSAVanillaIndexer)
    indexer_fp4.layer_idx = 0
    indexer_fp4.head_dim = 8
    indexer_fp4.use_fp4 = True
    cache_fp4 = torch.full((64,), 0x5A, dtype=torch.uint8)
    md_fp4 = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda _idx: cache_fp4),
        slot_mapping_fp8=torch.tensor([-1, 12], dtype=torch.int64),
        slot_mapping_scale=torch.tensor([-1, 28], dtype=torch.int64),
    )
    k_fp4 = torch.tensor([[1, 2, 3, 4], [21, 22, 23, 24]], dtype=torch.uint8)
    scale_fp4 = torch.tensor([[7, 8, 9, 10], [31, 32, 33, 34]], dtype=torch.uint8)
    indexer_fp4._update_k_cache(k_fp4, scale_fp4, md_fp4)
    assert torch.all(cache_fp4[:12] == 0x5A)
    assert cache_fp4[12:16].tolist() == [21, 22, 23, 24]
    assert torch.all(cache_fp4[16:28] == 0x5A)
    assert cache_fp4[28:32].tolist() == [31, 32, 33, 34]
    assert torch.all(cache_fp4[32:] == 0x5A)


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_helix", [False, True])
def test_helix_disables_skip_indexer_for_gen_reqs(enable_helix):
    """Short generation steps must not skip the indexer under Helix CP."""
    md = object.__new__(DSAtrtllmAttentionMetadata)
    md._num_contexts = 0
    md._num_generations = 1
    md._seq_lens = torch.tensor([1], dtype=torch.int32)
    md.enable_helix = enable_helix
    md.enable_indexer_skip = True
    md.num_sparse_topk = 2048
    md.kv_cache_params = SimpleNamespace(num_extra_kv_tokens=0)
    md.dense_topk_on_device = False
    md.prepare_dense_topk_indices = lambda *args, **kwargs: None
    md.prepare_for_skip_indexer(torch.tensor([8], dtype=torch.int32))
    assert md.skip_indexer_for_gen_reqs is (not enable_helix)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["no_hook", "coalesced", "disjoint"])
def test_recompute_slot_mappings_helix_host_gen_slot_rows_hook(mode):
    """Optional ``helix_host_gen_slot_rows`` hook coalesces overlapping uploads and appends disjoint ones."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer, IndexerParams

    class _TrackedBuffer:
        def __init__(self, n: int):
            self.data = torch.full((n,), -9, dtype=torch.int64)
            self.slices: list[slice] = []

        def __getitem__(self, key):
            buf = self

            class _View:
                def copy_(self, src, non_blocking=False):
                    buf.slices.append(key)
                    buf.data[key] = src

            return _View()

    fp8_dst = _TrackedBuffer(10)
    scale_dst = _TrackedBuffer(10)
    host_fp8 = torch.full((10,), -9, dtype=torch.int64)
    host_scale = torch.full((10,), -9, dtype=torch.int64)
    params = IndexerParams(
        num_contexts=0,
        num_generations=1,
        num_ctx_tokens=0,
        head_dim=128,
        quant_block_size=128,
        tokens_per_block=4,
        compress_ratio=1,
        request_ids=[0],
        num_past_tokens=[0],
        seq_lens=torch.tensor([2], dtype=torch.int32),
        data_bytes_per_token=128,
    )
    md = SimpleNamespace(
        enable_helix=True,
        num_generations=1,
        host_indexer_k_cache_block_offsets=torch.tensor([[0, 1]], dtype=torch.int32),
        host_slot_mapping_fp8=host_fp8,
        host_slot_mapping_scale=host_scale,
        slot_mapping_fp8=fp8_dst,
        slot_mapping_scale=scale_dst,
    )
    if mode == "coalesced":

        def _rewrite(_params):
            md.host_slot_mapping_fp8[1:4] = torch.tensor([-1, 777, 888], dtype=torch.int64)
            md.host_slot_mapping_scale[1:4] = torch.tensor([-1, 77, 88], dtype=torch.int64)
            return slice(1, 4)

        md.helix_host_gen_slot_rows = _rewrite
    elif mode == "disjoint":

        def _rewrite(_params):
            md.host_slot_mapping_fp8[5:7] = torch.tensor([555, 666], dtype=torch.int64)
            md.host_slot_mapping_scale[5:7] = torch.tensor([55, 66], dtype=torch.int64)
            return slice(5, 7)

        md.helix_host_gen_slot_rows = _rewrite

    Indexer.recompute_slot_mappings(md, params)
    if mode == "no_hook":
        assert fp8_dst.slices == [slice(None, 2, None)]
        assert scale_dst.slices == [slice(None, 2, None)]
        assert torch.equal(fp8_dst.data[:2], host_fp8[:2])
    elif mode == "coalesced":
        assert fp8_dst.slices == [slice(0, 4, None)]
        assert scale_dst.slices == [slice(0, 4, None)]
        assert fp8_dst.data[1:4].tolist() == [-1, 777, 888]
        assert scale_dst.data[1:4].tolist() == [-1, 77, 88]
    else:
        assert fp8_dst.slices == [slice(0, 2, None), slice(5, 7, 1)]
        assert scale_dst.slices == [slice(0, 2, None), slice(5, 7, 1)]
        assert fp8_dst.data[5:7].tolist() == [555, 666]
        assert scale_dst.data[5:7].tolist() == [55, 66]


@pytest.mark.cpu_only
def test_sparse_attn_predict_nvfp4_context_uses_local_layer_pool(monkeypatch):
    """Mixed-pool ``sparse_attn_predict`` dispatches NVFP4 gather per layer pool dtype,
    not by manager dtype alone."""
    import tensorrt_llm.bindings

    slots, nvfp4_pages, fp8_pages, tokens_per_block, head_dim = 5, 22, 2, 64, 576
    nvfp4_pool = torch.zeros(
        slots, nvfp4_pages, 1, tokens_per_block * head_dim // 2, dtype=torch.int8
    )
    fp8_pool = torch.zeros(
        slots, fp8_pages, 1, tokens_per_block * head_dim, dtype=torch.float8_e4m3fn
    )
    pools = {3: nvfp4_pool, 91: fp8_pool}
    asked: list[int] = []

    def get_primary_pool(layer_idx: int) -> torch.Tensor:
        asked.append(layer_idx)
        return pools[layer_idx]

    manager = SimpleNamespace(
        dtype=tensorrt_llm.bindings.DataType.NVFP4,
        tokens_per_block=tokens_per_block,
        head_dim=head_dim,
        mla_kv_cache_residual_dim=64,
        get_primary_pool=get_primary_pool,
        get_unique_primary_pool=lambda: (_ for _ in ()).throw(
            AssertionError("mixed manager must not call get_unique_primary_pool")
        ),
        get_primary_pool_page_index_params=lambda layer_idx: (
            (nvfp4_pages, layer_idx + 4) if layer_idx == 3 else (fp8_pages, 0)
        ),
    )

    topk_indices = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.int32)
    metadata = SimpleNamespace(
        kv_cache_manager=manager,
        num_ctx_tokens=2,
        num_tokens=2,
        num_contexts=1,
        num_seqs=1,
        num_ctx_mla_kv_tokens=8,
        shared_topk_indices=topk_indices,
        block_table=torch.arange(4, dtype=torch.int32).view(1, 4),
        req_idx_per_token=torch.tensor([0, 0], dtype=torch.int32),
        ctx_kv_indptr=torch.tensor([0, 8], dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.zeros(1, dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.zeros(1, dtype=torch.int32),
        has_mixed_precision_high_rows=False,
        nvfp4_mla_context_fp8_scratch=None,
        in_mtp_draft_loop=False,
        _pool_cache_valid=False,
        _cached_pool_key=None,
        _cached_pool_view=None,
        _cached_num_pool_tokens=0,
        _cached_tokens_per_block=0,
        check_shared_topk_fallback=lambda _local_idx: None,
    )
    metadata._ensure_pool_view_cached = MethodType(
        DSAtrtllmAttentionMetadata._ensure_pool_view_cached, metadata
    )

    backend = SimpleNamespace(
        indexer=None,
        sparse_params=SimpleNamespace(enable_kv_cache_offload=False),
        get_local_layer_idx=Mock(return_value=3),
        _nvfp4_mla_kv_scale_quant_orig=torch.ones(1, dtype=torch.float32),
    )
    backend._remap_topk_to_global = MethodType(DSATrtllmAttention._remap_topk_to_global, backend)
    backend._grouped_remap_topk_to_global = Mock(return_value=None)

    gather_calls: list[tuple] = []
    gen_gather_calls: list[tuple] = []
    remapped = torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=torch.int32)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "nvfp4_mla_context_kv_cache_gather",
        lambda *args: gather_calls.append(args),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "nvfp4_mla_kv_cache_gather",
        lambda *args: gen_gather_calls.append(args),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "convert_req_index_to_global",
        lambda *args: remapped,
        raising=False,
    )

    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        sparse_backend_args=DSABackendForwardArgs(indexer_intermediates=[]),
    )
    compact_indices, extra = DSATrtllmAttention.sparse_attn_predict(
        backend,
        torch.empty((2, 1)),
        None,
        metadata,
        forward_args,
    )

    assert extra is None
    assert compact_indices is not None and compact_indices.shape == topk_indices.shape
    assert set(asked) == {3}
    assert len(gather_calls) == 1
    gather_args = gather_calls[0]
    assert gather_args[9] == 3
    assert gather_args[12] == nvfp4_pages * tokens_per_block
    assert gather_args[13] == 7
    assert gather_args[15] == slots * nvfp4_pages * tokens_per_block
    assert metadata.nvfp4_mla_context_fp8_scratch is not None
    assert (
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr
        == metadata.nvfp4_mla_context_fp8_scratch.data_ptr()
    )

    # An FP8 layer on the same NVFP4 manager must bypass NVFP4 gather in both context and decode.
    backend.get_local_layer_idx.return_value = 91
    for input_type in (AttentionInputType.context_only, AttentionInputType.generation_only):
        fp8_args = AttentionForwardArgs(
            attention_input_type=input_type,
            sparse_backend_args=DSABackendForwardArgs(indexer_intermediates=[]),
        )
        out, fp8_extra = DSATrtllmAttention.sparse_attn_predict(
            backend,
            torch.empty((2, 1)),
            None,
            metadata,
            fp8_args,
        )
        assert fp8_extra is None
        assert out is remapped
        assert fp8_args.sparse_runtime_params.aux_kv_cache_pool_ptr is None
    assert len(gather_calls) == 1
    assert gen_gather_calls == []
    assert metadata._cached_pool_view is not None
    assert metadata._cached_pool_view.data_ptr() == fp8_pool.data_ptr()


@pytest.mark.cpu_only
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_vanilla_inline_scale_latent_round_trip(kv_layout):
    latent = torch.randn(3, 576, dtype=torch.bfloat16)

    packed = DSAVanillaAttention._pack_inline_scale_latent(latent, torch.bfloat16)
    # Logical pages are physically reordered, with padding between valid IDs
    # and only one live token in the final two-token page.
    kv_cache = torch.zeros(3, 1, 2, 1, packed.shape[-1], dtype=packed.dtype)
    kv_cache[2, 0, :, 0, :] = packed[:2]
    kv_cache[0, 0, 0, 0, :] = packed[2]
    if kv_layout == "HND":
        kv_cache = kv_cache.transpose(2, 3)
    actual = DSAVanillaAttention._load_latent_cache(
        kv_cache, [2, -1, 0], latent.shape[0], kv_layout, use_fp8_ds_mla=True
    )

    assert packed.shape == (3, 328)
    torch.testing.assert_close(actual[:, 512:], latent[:, 512:].float())
    torch.testing.assert_close(actual[:, :512], latent[:, :512].float(), atol=0.05, rtol=0.05)


def _make_vanilla_scoring_metadata(*, skip_context=False):
    dense_topk = torch.tensor([[0, -1], [0, 1], [0, 1]], dtype=torch.int32)
    return SimpleNamespace(
        num_contexts=1,
        num_generations=1,
        num_seqs=2,
        num_ctx_tokens=2,
        num_tokens=3,
        seq_lens=torch.tensor([2, 1], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([2, 1], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([3, 3], dtype=torch.int32),
        compress_ratios=[1],
        skip_indexer_for_ctx_reqs=skip_context,
        skip_indexer_for_gen_reqs=False,
        topk_indices_buffer=dense_topk,
        in_mtp_draft_loop=False,
        indexer_skip_topk=False,
        shared_topk_indices=None,
        mtp_num_accepted=None,
        cuda_graph_buffers={},
        is_cuda_graph=False,
        get_empty=Mock(
            side_effect=lambda _, shape, **kwargs: torch.empty(shape, dtype=kwargs["dtype"])
        ),
    )


def _make_vanilla_scoring_indexer():
    indexer = DSAVanillaIndexer.__new__(DSAVanillaIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_topk = 2
    indexer.use_fp4 = False
    indexer.mtp_index_share = False
    indexer._gather_keys = MethodType(
        lambda _self, metadata, seq_idx, kv_len: torch.tensor(
            [[1.0], [3.0], [2.0]] if seq_idx == 0 else [[4.0], [1.0], [2.0]]
        )[:kv_len],
        indexer,
    )
    return indexer


@pytest.mark.cpu_only
def test_vanilla_indexer_uses_dense_topk_when_context_scoring_is_skipped():
    indexer = _make_vanilla_scoring_indexer()
    metadata = _make_vanilla_scoring_metadata(skip_context=True)
    indexer._gather_keys = Mock(side_effect=AssertionError("indexer scoring was not skipped"))

    actual = indexer.sparse_attn_indexer(
        metadata,
        hidden_states=torch.empty(2, 1),
        q_fp8=torch.ones(2, 1, 1),
        k_fp8=torch.empty(0),
        k_scale=torch.empty(0),
        weights=torch.ones(2, 1),
        is_generation=False,
    )

    torch.testing.assert_close(actual, metadata.topk_indices_buffer[:2])


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_self_sampling", [True, False])
def test_metadata_cache_geometry_comes_from_sparse_metadata_params(use_self_sampling):
    sparse_config = DeepSeekV4SparseAttentionConfig(
        compress_ratios=[1, 4, 128],
        index_head_dim=96,
        index_topk=512,
        indexer_k_dtype="fp8",
        enable_heuristic_topk=True,
        use_self_sampling_topk=use_self_sampling,
    )
    sparse_metadata_params = sparse_config.to_sparse_metadata_params()
    metadata = object.__new__(DSAtrtllmAttentionMetadata)
    metadata.sparse_metadata_params = sparse_metadata_params
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=256,
        max_seq_len=1048576,
        compressed_block_sizes={},
        get_cache_indices=Mock(),
    )
    metadata.is_cuda_graph = False
    metadata.create_buffers_for_mla_rope_append = Mock()
    metadata.create_buffers_for_indexer = Mock()

    with (
        (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.TrtllmAttentionMetadata.__post_init__"
            )
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.IS_CUTLASS_DSL_AVAILABLE",
            True,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.get_sm_version",
            return_value=100,
        ),
    ):
        DSAtrtllmAttentionMetadata.__post_init__(metadata)

    assert metadata.indexer_head_dim == 96
    assert metadata.compress_ratios == [1, 4, 128]
    assert metadata._indexer_compress_ratio == 4
    assert metadata._tokens_per_block == 64
    assert metadata.get_indexer_max_seq_len() == 262144
    # The metadata mirror of the two-level dispatch drives prior allocation.
    assert metadata.use_self_sampling_topk == use_self_sampling
    assert metadata.needs_gvr_prior == (not use_self_sampling)
    assert metadata.gvr_workspace is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "requested,cute_dsl_available,sm_100f,expected",
    [
        (True, True, True, True),
        (True, True, False, False),  # Hopper / SM120: the custom op raises
        (True, False, True, False),  # cutlass-dsl not installed
        (False, True, True, False),
    ],
)
def test_cute_dsl_paged_mqa_logits_gate(requested, cute_dsl_available, sm_100f, expected):
    """Metadata and Indexer take the same decision: metadata builds the DSL
    atom-split buffers and skips the sm90 MTP expansion off it."""
    sparse_config = DeepSeekV4SparseAttentionConfig(
        compress_ratios=[1, 4, 128],
        index_head_dim=96,
        index_topk=512,
        indexer_k_dtype="fp8",
        use_cute_dsl_paged_mqa_logits=requested,
    )
    metadata = object.__new__(DSAtrtllmAttentionMetadata)
    metadata.sparse_metadata_params = sparse_config.to_sparse_metadata_params()
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=256,
        compressed_block_sizes={},
        get_cache_indices=Mock(),
    )
    metadata.is_cuda_graph = False
    metadata.create_buffers_for_mla_rope_append = Mock()
    metadata.create_buffers_for_indexer = Mock()

    indexer_mod = "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer"
    with (
        (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.TrtllmAttentionMetadata.__post_init__"
            )
        ),
        patch(f"{indexer_mod}.IS_CUTLASS_DSL_AVAILABLE", cute_dsl_available),
        patch(f"{indexer_mod}.is_sm_100f", return_value=sm_100f),
    ):
        DSAtrtllmAttentionMetadata.__post_init__(metadata)
        indexer_decision = resolve_cute_dsl_paged_mqa_logits(
            sparse_config.to_sparse_params().use_cute_dsl_paged_mqa_logits
        )
        assert metadata.use_cute_dsl_paged_mqa_logits is expected
    assert indexer_decision is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "next_n,kernel_atoms,batch_size,max_ctx,expected",
    [
        (4, (1, 2, 3, 4), 32, 65536, (1, 4, 1)),  # exact atom: caller-side, unchanged
        (6, (1, 2, 3), 32, 65536, (2, 3, 1)),  # exact divisor 3: caller-side
        (7, (1, 2, 3, 4), 128, 65536, (1, 4, 2)),  # in-kernel 4 + 3: fewer waves
        (7, (1, 2, 3), 128, 65536, (1, 3, 3)),  # FP4: 3 + 2 + 2
        (5, (1, 2, 3, 4), 128, 65536, (1, 3, 2)),  # tile = widest atom (3 + 2)
        (7, (1, 2, 3, 4), 1, 4096, (7, 1, 1)),  # wave tie: keep atom 1
        (7, (1, 2, 3), 1, 65536, (7, 1, 1)),  # B=1: too few waves for the split to pay
        (7, (1, 2, 3), 32, 4096, (1, 3, 3)),  # 24 atom-1 waves: split
        (7, (1, 2, 3, 4), 0, 0, (1, 4, 2)),  # workload unknown: fewer KV passes
    ],
)
def test_pick_dsl_split(next_n, kernel_atoms, batch_size, max_ctx, expected):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _pick_dsl_split

    got = _pick_dsl_split(
        next_n, num_sms=148, batch_size=batch_size, max_ctx=max_ctx, kernel_atoms=kernel_atoms
    )
    assert got == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("next_n,num_atoms", [(4, 2), (5, 2), (7, 2), (7, 3), (8, 3)])
def test_atom_ctx_offsets_match_kernel(next_n, num_atoms):
    """The indexer's stagger must equal the kernel's _atom_ctx_len stagger."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _atom_ctx_offsets
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.mqa_logits_util import (
        atom_tokens_after,
    )

    base, rem = divmod(next_n, num_atoms)
    assert _atom_ctx_offsets(next_n, num_atoms) == [
        atom_tokens_after(i, num_atoms, base, rem, next_n) for i in range(num_atoms)
    ]


@pytest.mark.cpu_only
def test_cute_dsl_paged_mqa_logits_default_is_aligned():
    """ModelConfig.from_pretrained's no-config fallback reads the config
    default, so the config classes and DSAParams must agree on it."""
    assert DeepSeekSparseAttentionConfig().use_cute_dsl_paged_mqa_logits is True
    assert DeepSeekV4SparseAttentionConfig().use_cute_dsl_paged_mqa_logits is True
    assert DSAParams().use_cute_dsl_paged_mqa_logits is True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(), True),
        (dict(sm_version=103, index_topk=2048, compress_ratio=4), True),
        (dict(sm_version=107), False),
        (dict(sm_version=107, is_prefill=False), False),
        (dict(sm_version=107, sm107_decode=True), True),
        (dict(sm_version=107, sm107_decode=True, index_topk=256), False),
        (dict(sm_version=107, sm107_decode=True, compress_ratio=2), False),
        (dict(sm_version=107, sm107_decode=True, is_cute_dsl_available=False), False),
        (dict(sm_version=107, sm107_decode=True, use_self_sampling_topk=False), False),
        (dict(sm_version=107, sm107_decode=True, enable_heuristic_topk=False), False),
        (dict(sm_version=107, is_prefill=True), True),
        (dict(sm_version=107, is_prefill=True, index_topk=1024), True),
        (dict(sm_version=107, is_prefill=True, index_topk=2048), True),
        (dict(sm_version=107, is_prefill=True, index_topk=256), False),
        (dict(sm_version=107, is_prefill=True, compress_ratio=2), False),
        (dict(sm_version=107, is_prefill=True, is_cute_dsl_available=False), False),
        (dict(sm_version=107, is_prefill=True, use_self_sampling_topk=False), False),
        (dict(sm_version=107, is_prefill=True, enable_heuristic_topk=False), False),
        (dict(sm_version=100, is_prefill=True), True),
        (dict(sm_version=103, is_prefill=True), True),
        (dict(sm_version=120, is_prefill=True), False),
        (dict(enable_heuristic_topk=False), False),
        (dict(use_self_sampling_topk=False), False),
        (dict(is_cute_dsl_available=False), False),
        (dict(sm_version=120), False),
        (dict(index_topk=256), False),
        (dict(compress_ratio=2), False),
    ],
)
def test_use_self_sampling_gvr(kwargs, expected):
    base = dict(
        enable_heuristic_topk=True,
        use_self_sampling_topk=True,
        index_topk=512,
        compress_ratio=1,
        is_cute_dsl_available=True,
        sm_version=100,
    )
    base.update(kwargs)
    assert use_self_sampling_gvr(**base) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_self_sampling_topk", [True, False])
@pytest.mark.parametrize("use_gvr_emission", [False, True])
def test_use_gvr_emission_threads_to_params(use_gvr_emission, use_self_sampling_topk):
    """The emission block-skip flag (third GVR dispatch param) threads from the
    sparse-attention config into both DSAParams and DSAMetadataParams,
    independently of the V1/V2 selection. The runtime indexer gate additionally
    requires the temporal-hint (V1) path + FP4 + paged-MQA to take effect."""
    sparse_config = DeepSeekV4SparseAttentionConfig(
        compress_ratios=[1, 4, 128],
        index_head_dim=96,
        index_topk=512,
        indexer_k_dtype="fp8",
        enable_heuristic_topk=True,
        use_self_sampling_topk=use_self_sampling_topk,
        use_gvr_emission=use_gvr_emission,
    )
    assert sparse_config.to_sparse_params().use_gvr_emission is use_gvr_emission
    assert sparse_config.to_sparse_metadata_params().use_gvr_emission is use_gvr_emission


@pytest.mark.cpu_only
def test_use_gvr_emission_defaults_off():
    """Default keeps the emission block-skip optimization disabled end to end."""
    sparse_config = DeepSeekV4SparseAttentionConfig(index_topk=512)
    assert sparse_config.use_gvr_emission is False
    assert sparse_config.to_sparse_params().use_gvr_emission is False
    assert sparse_config.to_sparse_metadata_params().use_gvr_emission is False


@pytest.mark.parametrize(
    "enable_heuristic,use_cute_dsl,sm_version,compress_ratio,next_n,should_warmup",
    [
        (True, True, 100, 1, 1, False),
        (False, True, 100, 1, 1, True),
        (True, True, 90, 1, 1, True),
        (False, True, 100, 4, 2, False),
        (False, False, 100, 1, 1, False),
    ],
)
def test_metadata_warmup_cute_dsl_radix_topk_dispatch(
    enable_heuristic,
    use_cute_dsl,
    sm_version,
    compress_ratio,
    next_n,
    should_warmup,
):
    metadata = SimpleNamespace(
        sparse_metadata_params=SimpleNamespace(
            enable_heuristic_topk=enable_heuristic,
        ),
        use_cute_dsl_topk=use_cute_dsl,
        num_sparse_topk=512,
        sparse_mla_topk=384,
        kv_cache_manager=SimpleNamespace(),
        _indexer_compress_ratio=compress_ratio,
        get_indexer_max_seq_len=Mock(return_value=32768),
        num_sms=148,
    )

    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.get_sm_version",
            return_value=sm_version,
        ),
        patch(
            "tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops.warmup_cute_dsl_radix_topk_decode"
        ) as cute_dsl_radix,
    ):
        DSAtrtllmAttentionMetadata.warmup_cute_dsl_radix_topk(
            metadata,
            next_n,
        )

    if should_warmup:
        cute_dsl_radix.assert_called_once_with(
            top_k=384,
            num_cols=32768,
            next_n=next_n,
            dtype=torch.float32,
            num_sms=148,
        )
    else:
        cute_dsl_radix.assert_not_called()


@pytest.mark.parametrize(
    "use_self_sampling,sm_version,msl_c,should_warmup",
    [
        (True, 100, 65536, True),
        (True, 100, 30001, True),  # odd msl_c must not skip the prefill leg
        (False, 100, 65536, False),  # temporal-hint layers: no prefill engine
        (True, 90, 65536, False),  # Hopper
        (True, 120, 65536, False),  # consumer Blackwell (SM120): engine is SM100/103-only
    ],
)
def test_metadata_warmup_selfsampling_prefill_leg(
    use_self_sampling, sm_version, msl_c, should_warmup
):
    """The self-sampling warmup drives BOTH the decode (varlen) and the prefill
    engines; the prefill leg sits before the DeepGEMM decode-stride guard so an
    odd msl_c cannot skip it."""
    metadata = SimpleNamespace(
        enable_gvr_topk=True,
        use_self_sampling_topk=use_self_sampling,
        sparse_mla_topk=512,
        _indexer_compress_ratio=4,
        kv_cache_manager=SimpleNamespace(),
        get_indexer_max_seq_len=Mock(return_value=msl_c),
        gvr_workspace=None,
        sparse_metadata_params=SimpleNamespace(use_cute_dsl_paged_mqa_logits=True),
        use_cute_dsl_paged_mqa_logits=True,
        num_sms=148,
    )
    ss_host = "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host"
    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.IS_CUTLASS_DSL_AVAILABLE",
            True,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.get_sm_version",
            return_value=sm_version,
        ),
        patch(f"{ss_host}.warmup_prefill") as warmup_prefill,
        patch(f"{ss_host}.warmup_varlen"),
    ):
        DSAtrtllmAttentionMetadata.warmup_selfsampling_topk(
            metadata,
            next_n=1,
            batch_sizes=[8],
        )

    if should_warmup:
        warmup_prefill.assert_called_once_with(512, max(msl_c, 32768))
    else:
        warmup_prefill.assert_not_called()


def test_kv_lens_row_reorder_threshold():
    """Prepare row order only when CuTe DSL GVR has enough decode rows."""
    num_sms = 16
    next_n = 2

    def make_mock(num_generations, kv_lens_list):
        kv_lens_cuda = torch.tensor(kv_lens_list, dtype=torch.int32, device="cuda")
        row_order_buffer = torch.zeros(64, dtype=torch.int32, device="cuda")
        return SimpleNamespace(
            needs_gvr_prior=True,
            num_generations=num_generations,
            num_sms=num_sms,
            max_draft_tokens=next_n - 1,
            gen_token_stride=next_n,
            num_contexts=0,
            num_seqs=num_generations,
            kv_lens_cuda=kv_lens_cuda,
            kv_lens_row_reorder_buffer=row_order_buffer,
            kv_lens_row_reorder=None,
        )

    kv_lens = [4, 1, 8, 2, 16, 3, 12, 6, 7, 9, 5, 11, 13, 10, 14, 15]

    metadata_below = make_mock(1, [1000])
    DSAtrtllmAttentionMetadata._compute_kv_lens_row_reorder(metadata_below)
    assert metadata_below.kv_lens_row_reorder is None

    metadata_at = make_mock(num_sms, kv_lens)
    DSAtrtllmAttentionMetadata._compute_kv_lens_row_reorder(metadata_at)
    row_order = metadata_at.kv_lens_row_reorder.cpu().tolist()
    assert [kv_lens[i] for i in row_order] == sorted(kv_lens, reverse=True)


@skip_pre_hopper
def test_gvr_prior_writeback_uses_aux_stream():
    batch_size = 2
    index_topk = 4
    cache_manager, sparse_config = create_dsa_cache_manager(
        batch_size=batch_size,
        head_dim=128,
        tokens_per_block=64,
        max_seq_len=64,
        num_layers=1,
        index_topk=index_topk,
    )
    try:
        request_ids = list(range(batch_size))
        kv_lens = torch.full((batch_size,), index_topk, dtype=torch.int32)
        cache_manager.add_dummy_requests(
            request_ids,
            kv_lens.tolist(),
            is_gen=False,
        )
        metadata = _create_mock_metadata(
            request_ids,
            batch_size,
            num_contexts=0,
            num_generations=batch_size,
            seq_lens=torch.ones(batch_size, dtype=torch.int32),
            kv_lens=kv_lens,
            num_cached_tokens=[index_topk - 1] * batch_size,
            cache_manager=cache_manager,
            num_ctx_tokens=0,
            num_tokens=batch_size,
            index_topk=index_topk,
            enable_indexer_skip=True,
        )
        indexer = create_indexer(sparse_config)
        # temporal GVR consumes the prior; force it independent of hardware
        indexer.top_k.decode_implementation = TopKImplementation.CUTE_DSL_GVR
        indexer.top_k.gvr_self_sampling = False
        indexer.aux_stream = torch.cuda.Stream()
        metadata.gvr_prior_indices = torch.zeros(
            (cache_manager.num_local_layers, batch_size, index_topk),
            device="cuda",
            dtype=torch.int32,
        )
        hidden_states = torch.empty((batch_size, 1), device="cuda")
        unused = torch.empty((batch_size, 1), device="cuda")

        with with_multi_stream(True):
            topk_indices = indexer.sparse_attn_indexer(
                metadata,
                hidden_states,
                unused,
                unused,
                unused,
                unused,
            )
            assert indexer._prev_topk_copy_pending
            indexer.maybe_join_prev_topk_copy()

        local_layer = cache_manager.layer_offsets[indexer.layer_idx]
        torch.testing.assert_close(
            metadata.gvr_prior_indices[local_layer, :batch_size],
            topk_indices,
        )
        assert not indexer._prev_topk_copy_pending
    finally:
        cache_manager.shutdown()


@pytest.mark.cpu_only
def test_shared_topk_lifecycle(monkeypatch):
    # This test exercises the shared-topk buffer read/write lifecycle, not the
    # cross-layer group-remap fan-out (covered by the test_group_remap_* tests).
    # Keep the remap on the per-layer path so it flows through the patched
    # transform below.
    monkeypatch.setattr(dsa_backend, "_GROUP_REMAP", False)

    sparse_config = DeepSeekSparseAttentionConfig(
        index_n_heads=1,
        index_head_dim=8,
        index_topk=3,
        skip_indexer_for_short_seqs=False,
    )
    pretrained_config = SimpleNamespace(
        num_hidden_layers=2,
        index_topk_pattern=["F", "S"],
    )
    sparse_metadata_params = sparse_config.to_sparse_metadata_params(
        pretrained_config=pretrained_config
    )
    assert sparse_metadata_params.has_shared_indexer_layers

    metadata = object.__new__(DSAtrtllmAttentionMetadata)
    metadata.sparse_metadata_params = sparse_metadata_params
    metadata._skipped_topk_groups = {}
    metadata.max_num_sequences = 2
    metadata.max_num_tokens = 4
    metadata.num_sparse_topk = 3
    metadata._radix_rows_per_sequence = 1
    metadata.num_sms = 1
    metadata.cuda_graph_buffers = None
    metadata.kv_cache_manager = SimpleNamespace(max_blocks_per_seq=2)
    metadata.enable_context_mla_with_cached_kv = False
    metadata.enable_indexer_skip = False
    metadata.enable_gvr_topk = False
    metadata.needs_gvr_prior = False
    metadata.get_empty = Mock(
        side_effect=lambda _, shape, **kwargs: torch.empty(tuple(shape), dtype=kwargs["dtype"])
    )
    metadata._create_kv_lens_2d_buffer = Mock()
    metadata.create_expanded_buffers = Mock()
    metadata._ragged_num_rows = 0
    metadata._attn_num_rows = 0

    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.prefer_pinned",
        return_value=False,
    ):
        metadata.create_buffers_for_indexer()

    buffer = metadata.shared_topk_indices
    assert buffer.shape == (4, 3)

    context_topk = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.int32)
    generation_topk = torch.tensor([[2, 1, 0], [3, 2, 1]], dtype=torch.int32)
    # Offload off: sparse_attn_predict routes decode batches to the arena when it is on,
    # which is a different path from the topk sharing under test.
    sparse_params = SimpleNamespace(enable_kv_cache_offload=False)
    full_backend = SimpleNamespace(
        indexer=SimpleNamespace(
            forward_from_projected=Mock(side_effect=[context_topk, generation_topk])
        ),
        get_local_layer_idx=Mock(return_value=0),
        sparse_params=sparse_params,
    )
    shared_backend = SimpleNamespace(
        indexer=None,
        get_local_layer_idx=Mock(return_value=1),
        sparse_params=sparse_params,
    )
    # sparse_attn_predict dispatches the local->global remap through the
    # backend's own _remap_topk_to_global; bind the real method onto the stubs.
    for backend in (full_backend, shared_backend):
        backend._remap_topk_to_global = MethodType(
            DSATrtllmAttention._remap_topk_to_global, backend
        )
    metadata._num_ctx_tokens = context_topk.shape[0]
    metadata._num_tokens = context_topk.shape[0] + generation_topk.shape[0]
    backend_args = DSABackendForwardArgs(indexer_intermediates=[])

    def _predict(backend, input_type):
        return DSATrtllmAttention.sparse_attn_predict(
            backend,
            torch.empty((2, 1)),
            None,
            metadata,
            AttentionForwardArgs(
                attention_input_type=input_type,
                sparse_backend_args=backend_args,
            ),
        )[0]

    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.backend."
        "transform_local_topk_and_prepare_pool_view",
        side_effect=lambda topk, *_: (topk.clone(), None),
    ):
        _predict(full_backend, AttentionInputType.context_only)
        _predict(full_backend, AttentionInputType.generation_only)
        torch.testing.assert_close(
            metadata.shared_topk_indices,
            torch.cat([context_topk, generation_topk]),
        )
        torch.testing.assert_close(
            _predict(shared_backend, AttentionInputType.context_only),
            context_topk,
        )
        torch.testing.assert_close(
            _predict(shared_backend, AttentionInputType.generation_only),
            generation_topk,
        )

    metadata._invalidate_pool_view_cache = Mock()
    metadata.kv_cache_manager = None
    metadata._num_tokens = 0
    metadata._num_generations = 0
    metadata.kv_lens_cuda = torch.empty(0, dtype=torch.int32)
    metadata.prepare_dense_topk_indices = Mock()
    metadata.on_update_kv_lens()

    assert metadata.shared_topk_indices is buffer


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_kv_len_update_refreshes_ragged_rows_only_when_enabled(enabled):
    metadata = DSAtrtllmAttentionMetadata.__new__(DSAtrtllmAttentionMetadata)
    metadata.kv_cache_manager = None
    metadata._num_tokens = 0
    metadata._num_generations = 0
    metadata.enable_ragged_verification = enabled
    metadata._invalidate_pool_view_cache = Mock()
    metadata._compute_kv_lens_row_reorder = Mock()
    metadata.prepare_dense_topk_indices = Mock()
    metadata.kv_lens_cuda = None
    metadata.refresh_ragged_row_kv_lens = Mock()
    metadata.refresh_token_major_gen_rows = Mock()

    with (
        patch.object(TrtllmAttentionMetadata, "on_update_kv_lens"),
        (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata._fused_dsa_meta_enabled",
                return_value=False,
            )
        ),
    ):
        metadata.on_update_kv_lens()

    expected_calls = int(enabled)
    assert metadata.refresh_ragged_row_kv_lens.call_count == expected_calls
    assert metadata.refresh_token_major_gen_rows.call_count == expected_calls


@pytest.mark.cpu_only
def test_indexer_post_load_weights_caches_fused_weight():
    indexer = Indexer.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.wk = torch.nn.Linear(3, 2, bias=False)
    indexer.weights_proj = torch.nn.Linear(3, 4, bias=False)
    indexer.wk.weight.data.fill_(1.0)
    indexer.weights_proj.weight.data.fill_(2.0)

    indexer.post_load_weights()

    assert indexer._fused_wk_wp_weight.shape == (6, 3)
    assert torch.equal(indexer._fused_wk_wp_weight[:2], indexer.wk.weight.data)
    assert torch.equal(indexer._fused_wk_wp_weight[2:], indexer.weights_proj.weight.data)
    assert not hasattr(indexer, "_weights_transformed")


@skip_pre_hopper
@pytest.mark.parametrize(
    "use_cute_dsl,enable_heuristic,expected_decode",
    [
        (False, False, TopKImplementation.CUDA_RADIX),
        (True, False, TopKImplementation.CUTE_DSL_RADIX),
        (False, True, TopKImplementation.CUTE_DSL_GVR),
        (True, True, TopKImplementation.CUTE_DSL_GVR),
    ],
)
def test_indexer_configures_one_top_k_module(
    use_cute_dsl,
    enable_heuristic,
    expected_decode,
):
    sparse_config = DeepSeekSparseAttentionConfig(
        index_head_dim=128,
        index_n_heads=32,
        index_topk=128,
        use_cute_dsl_topk=use_cute_dsl,
        enable_heuristic_topk=enable_heuristic,
    )

    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.IS_CUTLASS_DSL_AVAILABLE",
            True,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.get_sm_version",
            return_value=100,
        ),
    ):
        indexer = create_indexer(sparse_config)

    assert isinstance(indexer.top_k, TopK)
    assert indexer.top_k.prefill_implementation == TopKImplementation.CUDA_RADIX
    assert indexer.top_k.decode_implementation == expected_decode
    if enable_heuristic:
        # index_topk=128 misses the self-sampling prerequisites, so the
        # default use_self_sampling_topk=True falls back to the temporal path.
        assert not indexer.top_k.gvr_self_sampling
        assert indexer.top_k.needs_gvr_prior


@skip_pre_hopper
@pytest.mark.parametrize(
    "use_self_sampling,use_cute_dsl,expected_decode",
    [
        (True, False, TopKImplementation.CUTE_DSL_GVR),
        (True, True, TopKImplementation.CUTE_DSL_GVR),
        (False, True, TopKImplementation.CUTE_DSL_GVR),
        (False, False, TopKImplementation.CUTE_DSL_GVR),
    ],
)
def test_indexer_two_level_gvr_dispatch(
    monkeypatch,
    use_self_sampling,
    use_cute_dsl,
    expected_decode,
):
    # The retired TRTLLM_GVR_SELF_SAMPLING env must be ignored: with
    # use_self_sampling_topk=False the temporal path must win regardless.
    monkeypatch.setenv("TRTLLM_GVR_SELF_SAMPLING", "1")
    sparse_config = DeepSeekSparseAttentionConfig(
        index_head_dim=128,
        index_n_heads=32,
        index_topk=512,
        use_cute_dsl_topk=use_cute_dsl,
        enable_heuristic_topk=True,
        use_self_sampling_topk=use_self_sampling,
    )

    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.IS_CUTLASS_DSL_AVAILABLE",
            True,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.get_sm_version",
            return_value=100,
        ),
    ):
        indexer = create_indexer(sparse_config)

    assert indexer.top_k.decode_implementation == expected_decode
    assert indexer.top_k.gvr_self_sampling == use_self_sampling
    assert indexer.top_k.needs_gvr_prior == (not use_self_sampling)
    # Prefill uses the self-sampling engine on exactly the self-sampling
    # layers; the temporal-hint layers keep the exact radix prefill.
    expected_prefill = (
        TopKImplementation.CUTE_DSL_GVR if use_self_sampling else TopKImplementation.CUDA_RADIX
    )
    assert indexer.top_k.prefill_implementation == expected_prefill


@skip_pre_hopper
@pytest.mark.parametrize("hidden_size", [6144, 7168])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    "deterministic_flag", ["FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC"]
)
def test_indexer_projection_is_batch_invariant(
    monkeypatch, hidden_size, weight_dtype, deterministic_flag
):
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC", raising=False)
    monkeypatch.delenv("TRTLLM_DSA_INDEXER_BF16", raising=False)
    monkeypatch.setenv(deterministic_flag, "1")
    if weight_dtype == torch.bfloat16:
        monkeypatch.setenv("TRTLLM_DSA_INDEXER_BF16", "1")
    torch.manual_seed(32)
    indexer = create_indexer(
        DeepSeekSparseAttentionConfig(index_head_dim=128, index_n_heads=32, index_topk=128)
    )
    weight = (torch.randn(160, hidden_size, device="cuda") / hidden_size**0.5).bfloat16()
    weight = weight.to(weight_dtype)
    indexer._fused_wk_wp_weight = weight
    # A strided row view also covers hidden states sharing a larger activation buffer.
    hidden = torch.randn(34, hidden_size, dtype=torch.bfloat16, device="cuda")[::2]
    expected = (hidden.double() @ weight.double().T).to(weight_dtype)
    actual = indexer._project_k_and_weights(hidden)
    for batch_size in (1, 2, 3, 8):
        chunks = [
            indexer._project_k_and_weights(hidden[start : start + batch_size])
            for start in range(0, hidden.shape[0], batch_size)
        ]
        torch.testing.assert_close(torch.cat(chunks), actual, atol=0, rtol=0)
    permutation = torch.randperm(hidden.shape[0], device="cuda")
    reordered = indexer._project_k_and_weights(hidden[permutation])
    torch.testing.assert_close(reordered, actual[permutation], atol=0, rtol=0)
    tolerance = (1e-6, 1e-5) if weight_dtype == torch.float32 else (1e-3, 1e-2)
    torch.testing.assert_close(actual, expected, atol=tolerance[0], rtol=tolerance[1])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = indexer._project_k_and_weights(hidden)
    hidden.neg_()
    graph.replay()
    torch.testing.assert_close(replayed, indexer._project_k_and_weights(hidden), atol=0, rtol=0)


@skip_pre_hopper
@pytest.mark.parametrize(
    "flag_value,expected_dtype",
    [
        (None, torch.float32),
        ("0", torch.float32),
        ("1", torch.bfloat16),
    ],
)
def test_indexer_projection_dtype_follows_bf16_flag(monkeypatch, flag_value, expected_dtype):
    """wk/weights_proj dtype follows TRTLLM_DSA_INDEXER_BF16.

    Unset or "0" keeps the projection in fp32 (default); "1" runs it in the
    model dtype. create_indexer builds the Indexer with dtype=torch.bfloat16.
    """
    if flag_value is None:
        monkeypatch.delenv("TRTLLM_DSA_INDEXER_BF16", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DSA_INDEXER_BF16", flag_value)

    sparse_config = DeepSeekSparseAttentionConfig(
        index_head_dim=128,
        index_n_heads=32,
        index_topk=128,
    )

    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.get_sm_version",
        return_value=100,
    ):
        indexer = create_indexer(sparse_config)

    assert indexer._indexer_bf16 is (flag_value == "1")
    assert indexer.wk.dtype == expected_dtype
    assert indexer.weights_proj.dtype == expected_dtype


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_tree,is_dynamic,max_draft_len,max_total_draft_tokens,spec_tree_manager,rows_per_sequence",
    [
        (False, False, 7, 7, None, 8),
        (True, False, 3, 7, None, 8),
        (
            True,
            True,
            6,
            31,
            SimpleNamespace(_internal_buf_dim=60, dynamic_tree_max_topK=10),
            60,
        ),
    ],
)
def test_metadata_spec_update_resizes_radix_workspace(
    is_tree,
    is_dynamic,
    max_draft_len,
    max_total_draft_tokens,
    spec_tree_manager,
    rows_per_sequence,
):
    metadata = object.__new__(DSAtrtllmAttentionMetadata)
    metadata.max_num_sequences = 2
    metadata.max_draft_tokens = 0
    metadata._radix_rows_per_sequence = 1
    metadata.num_sparse_topk = 2
    metadata.is_cuda_graph = True
    metadata.nvfp4_mla_fp8_scratch = None
    metadata.kv_lens_cuda_2d = torch.empty(2, 1)
    metadata.kv_lens_expanded_host = torch.empty(2)
    metadata._create_kv_lens_2d_buffer = Mock()
    metadata.create_expanded_buffers = Mock()
    metadata._create_radix_aux_buffers = Mock()

    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata."
        "TrtllmAttentionMetadata.update_spec_dec_param"
    ):
        metadata.update_spec_dec_param(
            batch_size=2,
            is_spec_decoding_enabled=True,
            is_spec_dec_tree=is_tree,
            is_spec_dec_dynamic_tree=is_dynamic,
            max_draft_len=max_draft_len,
            max_total_draft_tokens=max_total_draft_tokens,
            spec_tree_manager=spec_tree_manager,
        )

    assert metadata._radix_rows_per_sequence == rows_per_sequence
    metadata._create_radix_aux_buffers.assert_called_once_with(True)


def create_dsa_cache_manager(
    batch_size: int,
    head_dim: int,
    tokens_per_block: int,
    max_seq_len: int,
    num_layers: int = 1,
    indexer_k_dtype: str = "fp8",
    index_topk: int = 2048,
    use_kv_cache_manager_v2: bool = True,
    pretrained_config=None,
):
    """Helper to create a DSA cache manager for testing."""

    sparse_attn_config = DeepSeekSparseAttentionConfig(
        index_head_dim=head_dim,
        index_n_heads=32,  # Default number of heads for indexer
        index_topk=index_topk,
        indexer_k_dtype=indexer_k_dtype,
    )

    # Create KV cache config
    kv_cache_config_cls = KvCacheConfig if use_kv_cache_manager_v2 else BindingKvCacheConfig
    kv_cache_config = kv_cache_config_cls(
        enable_block_reuse=False,
        max_tokens=max_seq_len * batch_size,
    )

    # Create mapping (single GPU, no parallelism)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)

    # Create cache manager
    # Use SELFKONLY for DSA (similar to MLA usage in _util.py)
    cache_manager_cls = DSACacheManagerV2 if use_kv_cache_manager_v2 else DSACacheManager
    cache_manager = cache_manager_cls(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        num_layers=num_layers,
        num_kv_heads=1,  # MQA
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        mapping=mapping,
        dtype=DataType.HALF,
        sparse_attention_config=sparse_attn_config,
        pretrained_config=pretrained_config,
    )

    return cache_manager, sparse_attn_config


@pytest.fixture
def dsa_cache_manager():
    """Factory for DSA cache managers that shuts every one down on teardown.

    KV cache manager V2 owns CUDA reservations that must be released
    deterministically; a manager left to the garbage collector is destroyed on
    a thread without a current CUDA context.
    """
    managers = []

    def make(**kwargs):
        manager, sparse_attn_config = create_dsa_cache_manager(**kwargs)
        managers.append(manager)
        return manager, sparse_attn_config

    yield make
    for manager in reversed(managers):
        manager.shutdown()


@pytest.mark.cpu_only
def test_transform_local_topk_uses_v2_page_mapping():
    """Use the V2 pool scale and offset when flattening DSA indices."""
    cache_manager = SimpleNamespace(
        _primary_pool_page_index_params=[(3, 1)],
        get_primary_pool_page_index_params=None,
    )
    cache_manager.get_primary_pool_page_index_params = MethodType(
        DSACacheManagerV2.get_primary_pool_page_index_params,
        cache_manager,
    )
    req_idx = torch.tensor([0], dtype=torch.int32)
    block_table = torch.tensor([[3, 7]], dtype=torch.int32)
    topk_indices = torch.tensor([[6]], dtype=torch.int32)
    metadata = SimpleNamespace(
        kv_cache_manager=cache_manager,
        _ensure_pool_view_cached=Mock(),
        _cached_block_table_ctx=block_table,
        _cached_req_idx_ctx=req_idx,
        _cached_tokens_per_block=4,
        _cached_pool_view=torch.empty(0),
    )
    expected_indices = torch.tensor([[90]], dtype=torch.int32)

    with patch(
        "torch.ops.trtllm.convert_req_index_to_global",
        return_value=expected_indices,
    ) as convert:
        actual, _ = transform_local_topk_and_prepare_pool_view(
            topk_indices,
            metadata,
            layer_idx=0,
        )

    torch.testing.assert_close(actual, expected_indices)
    convert.assert_called_once_with(req_idx, block_table, topk_indices, 4, 1, 12, 1)


# ===================================================================
# Cross-layer group-remap fan-out (TRTLLM_DISABLE_DSA_GROUP_REMAP)
# ===================================================================
#
# These tests validate the Python orchestration on top of the
# convert_req_index_to_global_grouped custom op (the kernel/op arithmetic is
# covered in test_cpp_custom_ops.py): the group layout built from the indexer
# layer mask, the leader-computes / follower-reads dispatch, the per-layer
# fallbacks, and bit-exact equivalence to the single-layer path -- including
# under CUDA-graph capture/replay. Because the grouped remap is bit-identical to
# the per-layer path, this equivalence is the feature's correctness contract
# (there is no runtime shadow check in the model path).


def _make_group_remap_metadata(
    mask, params_by_layer, num_tokens, num_requests, num_topk, block_size, device, seed=7
):
    """Build a stub DSA metadata + KV manager that exercises the group-remap path.

    ``mask[i]`` marks layer ``i`` as a full-indexer (group leader) layer;
    ``params_by_layer[i] == (page_scale, layer_offset)`` is what the KV manager
    reports for layer ``i``. The cached ``block_table`` / ``req_idx`` are shared
    across layers (as in a real forward). ``_ensure_group_remap_struct`` is bound
    from the real metadata class so the actual layout logic is under test.
    """
    torch.manual_seed(seed)
    max_blocks_per_req = 64
    kvm = SimpleNamespace(
        indexer_k_cache_local_layer_mask=list(mask),
        get_primary_pool_page_index_params=lambda i: params_by_layer[i],
    )
    req_idx = torch.randint(0, num_requests, (num_tokens,), dtype=torch.int32, device=device)
    block_table = torch.randint(
        0, 1000, (num_requests, max_blocks_per_req), dtype=torch.int32, device=device
    )
    # Padding (-1) in the later half of the block table.
    block_table[:, max_blocks_per_req // 2 :] = -1
    metadata = SimpleNamespace(
        kv_cache_manager=kvm,
        shared_topk_indices=torch.empty(0, dtype=torch.int32, device=device),
        block_table=None,
        in_mtp_draft_loop=False,
        _pool_cache_valid=True,
        _group_remap_struct=None,
        _group_remap_struct_kv_id=0,
        _group_remap_batched={},
        _skipped_topk_groups={},
        _ensure_pool_view_cached=Mock(),
        _cached_block_table_gen=block_table,
        _cached_req_idx_gen=req_idx,
        _cached_block_table_ctx=block_table,
        _cached_req_idx_ctx=req_idx,
        _cached_tokens_per_block=block_size,
        _cached_pool_view=torch.empty(0, device=device),
    )
    metadata._ensure_group_remap_struct = MethodType(
        DSAtrtllmAttentionMetadata._ensure_group_remap_struct, metadata
    )
    metadata.skip_shared_topk_copy = MethodType(
        DSAtrtllmAttentionMetadata.skip_shared_topk_copy, metadata
    )
    metadata.check_shared_topk_fallback = MethodType(
        DSAtrtllmAttentionMetadata.check_shared_topk_fallback, metadata
    )
    # Bind the real per-step cache invalidation so tests exercise the actual
    # clear of _group_remap_batched at forward boundaries.
    metadata._invalidate_pool_view_cache = MethodType(
        DSAtrtllmAttentionMetadata._invalidate_pool_view_cache, metadata
    )
    return metadata, block_table, req_idx


def _make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=11):
    """Top-k indices within the valid (non-padded) half of the block table, with
    ~20% invalid (-1) entries."""
    torch.manual_seed(seed)
    max_valid_token = 32 * block_size - 1  # first 32 of 64 blocks are valid
    topk = torch.randint(
        0, max(max_valid_token, 1), (num_tokens, num_topk), dtype=torch.int32, device=device
    )
    topk[torch.rand(num_tokens, num_topk, device=device) < 0.2] = -1
    return topk


def _make_group_remap_backend(indexer, local_idx, backend_cls=DSATrtllmAttention):
    """Minimal backend exposing just what the remap helpers touch."""
    att = backend_cls.__new__(backend_cls)
    att.indexer = indexer
    att.get_local_layer_idx = lambda metadata: local_idx
    return att


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_remap_struct_layout():
    """`_ensure_group_remap_struct` groups consecutive shared layers under their
    leader and only activates genuine (>=2 member, uniform-scale) fan-outs."""
    device = torch.device("cuda")

    # F,S,S,F,S with a uniform page scale and distinct per-layer offsets.
    mask = [True, False, False, True, False]
    params = {0: (2, 0), 1: (2, 1), 2: (2, 2), 3: (2, 3), 4: (2, 4)}
    md, _, _ = _make_group_remap_metadata(mask, params, 4, 2, 128, 64, device)
    struct = md._ensure_group_remap_struct()
    assert struct["leader_of"] == [0, 0, 0, 3, 3]
    assert struct["slot_of"] == [0, 1, 2, 0, 1]
    assert struct["group_size"] == {0: 3, 3: 2}
    assert struct["group_active"] == {0: True, 3: True}
    assert struct["group_layer_ids"][0].tolist() == [0, 1, 2]
    assert struct["group_layer_ids"][3].tolist() == [3, 4]

    # All-full (e.g. dense per-layer indexer) -> singleton groups -> inert.
    md2, _, _ = _make_group_remap_metadata(
        [True, True, True], {0: (1, 0), 1: (1, 1), 2: (1, 2)}, 4, 2, 128, 64, device
    )
    struct2 = md2._ensure_group_remap_struct()
    assert all(not active for active in struct2["group_active"].values())
    assert struct2["group_layer_ids"] == {}

    # Non-uniform page scale within a group -> inactive (per-layer fallback).
    md3, _, _ = _make_group_remap_metadata(
        [True, False], {0: (2, 0), 1: (3, 1)}, 4, 2, 128, 64, device
    )
    struct3 = md3._ensure_group_remap_struct()
    assert struct3["group_active"][0] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_topk", [1, 128, 256, 257, 2048])
@pytest.mark.parametrize(
    "mask,params",
    [
        # F,S,S,F,S -- two groups, uniform scale, monotonic offsets.
        (
            [True, False, False, True, False],
            {0: (2, 0), 1: (2, 1), 2: (2, 2), 3: (2, 3), 4: (2, 4)},
        ),
        # F,S,S,S -- one big group, non-monotonic offsets.
        (
            [True, False, False, False],
            {0: (1, 5), 1: (1, 2), 2: (1, 8), 3: (1, 0)},
        ),
    ],
)
def test_group_remap_matches_per_layer(mask, params, num_topk):
    """Every grouped slice must be bit-identical to the per-layer single-op path."""
    device = torch.device("cuda")
    num_tokens, num_requests, block_size = 8, 4, 64
    md, _, _ = _make_group_remap_metadata(
        mask, params, num_tokens, num_requests, num_topk, block_size, device
    )
    topk = _make_group_remap_topk(num_tokens, num_topk, block_size, device)
    struct = md._ensure_group_remap_struct()

    # Leaders compute their whole group's batch in one launch.
    batched = {}
    for leader, active in struct["group_active"].items():
        if active:
            batched[leader] = transform_local_topk_and_prepare_pool_view_grouped(
                topk,
                md,
                struct["group_layer_ids"][leader],
                struct["group_scale"][leader],
                is_generation=True,
            )

    for local_idx in range(len(mask)):
        leader = struct["leader_of"][local_idx]
        assert struct["group_active"].get(leader, False), "expected an active group"
        grouped_out = batched[leader][struct["slot_of"][local_idx]]
        baseline, _ = transform_local_topk_and_prepare_pool_view(
            topk, md, local_idx, is_generation=True
        )
        assert torch.equal(grouped_out, baseline), f"layer {local_idx} diverged"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rubin", [False, True], ids=["shared", "rubin"])
def test_group_remap_dispatch_and_fallback(monkeypatch, rubin):
    """Followers use the grouped result or fall back only when local TopK was published."""
    module, backend_cls = dsa_backend, DSATrtllmAttention
    if rubin:
        from importlib import import_module

        module = import_module(
            "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa."
            "glm_5_2_nvfp4__sm_107__high_throughput.ops.attention.backend"
        )
        backend_cls = module.RubinDSATrtllmAttention
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size = 8, 4, 128, 64
    mask = [True, False, False, True, False]  # leaders at 0 and 3
    params = {0: (2, 0), 1: (2, 1), 2: (2, 2), 3: (2, 3), 4: (2, 4)}
    md, _, _ = _make_group_remap_metadata(
        mask, params, num_tokens, num_requests, num_topk, block_size, device
    )
    topk = _make_group_remap_topk(num_tokens, num_topk, block_size, device)

    def per_layer(idx, is_generation=True):
        out, _ = transform_local_topk_and_prepare_pool_view(
            topk, md, idx, is_generation=is_generation
        )
        return out

    leader = _make_group_remap_backend(indexer=object(), local_idx=0, backend_cls=backend_cls)
    follower = _make_group_remap_backend(indexer=None, local_idx=1, backend_cls=backend_cls)

    # Follower before the leader has run -> no cached batch -> fall back (None).
    assert follower._grouped_remap_topk_to_global(topk, md, 1, True) is None

    # Leader computes + caches; result equals the per-layer path.
    leader_out = leader._grouped_remap_topk_to_global(topk, md, 0, True)
    assert torch.equal(leader_out, per_layer(0))
    assert 0 in md._group_remap_batched

    # Follower now reads the cached slice; equals the per-layer path.
    follower_out = follower._grouped_remap_topk_to_global(topk, md, 1, True)
    assert torch.equal(follower_out, per_layer(1))

    # Inactive (singleton) group -> None.
    md_solo, _, _ = _make_group_remap_metadata(
        [True], {0: (2, 0)}, num_tokens, num_requests, num_topk, block_size, device
    )
    solo = _make_group_remap_backend(indexer=object(), local_idx=0, backend_cls=backend_cls)
    assert solo._grouped_remap_topk_to_global(topk, md_solo, 0, True) is None

    # Full dispatch via _remap_topk_to_global with the flag forced on: the
    # generation forward uses the grouped path, while context and MTP-draft keep
    # the per-layer path. All three must be bit-exact vs the per-layer op.
    monkeypatch.setattr(module, "_GROUP_REMAP", True)

    md._group_remap_batched.clear()
    assert torch.equal(leader._remap_topk_to_global(topk, md, is_generation=True), per_layer(0))

    assert torch.equal(
        leader._remap_topk_to_global(topk, md, is_generation=False),
        per_layer(0, is_generation=False),
    )

    md.in_mtp_draft_loop = True
    md._group_remap_batched.clear()
    assert torch.equal(leader._remap_topk_to_global(topk, md, is_generation=True), per_layer(0))
    md.in_mtp_draft_loop = False

    # Exercise publication through the same entry point as a generation forward.
    md._invalidate_pool_view_cache()
    md.shared_topk_indices = torch.full_like(topk, -1)
    md.num_tokens, md.num_ctx_tokens = num_tokens, 0
    md.sparse_metadata_params = SimpleNamespace(enable_kv_cache_offload=False)
    md.has_mixed_precision_high_rows = False
    leader.sparse_params = follower.sparse_params = md.sparse_metadata_params
    leader.indexer = SimpleNamespace(forward_from_projected=Mock(return_value=topk))
    args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        sparse_backend_args=DSABackendForwardArgs(indexer_intermediates=[]),
    )
    q = torch.empty((num_tokens, 1), device=device)

    def predict(layer):
        return layer.sparse_attn_predict(q, None, md, args)[0]

    predict(leader)
    assert (md.shared_topk_indices == -1).all()
    torch.testing.assert_close(predict(follower), per_layer(1))

    md._group_remap_batched.clear()
    with pytest.raises(RuntimeError, match="leader 0 skipped the copy"):
        predict(follower)

    # Stub the shared backend's downstream readers; the publication decision stays real.
    if not rubin:
        monkeypatch.setattr(leader, "_sparse_offload_arena_indices", Mock(return_value=topk))
        md.kv_cache_manager.mixed_precision_low_dtype = DataType.FP8
        md.kv_cache_manager.mixed_precision_high_dtype = DataType.FP8
        md.req_idx_per_token = md._cached_req_idx_gen
        monkeypatch.setattr(module, "mixed_precision_high_row_indices", Mock(return_value=topk))
    for offload, mixed_precision in [(True, False), (False, True)]:
        md.sparse_metadata_params.enable_kv_cache_offload = offload
        md.has_mixed_precision_high_rows = mixed_precision
        md.shared_topk_indices.fill_(-1)
        predict(leader)
        torch.testing.assert_close(md.shared_topk_indices, topk)

    md.has_mixed_precision_high_rows = False
    md._group_remap_batched.clear()
    torch.testing.assert_close(predict(follower), per_layer(1))

    predict(leader)
    md._invalidate_pool_view_cache()
    torch.testing.assert_close(predict(follower), per_layer(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_remap_matches_per_layer_cuda_graph():
    """The grouped remap must be CUDA-graph safe: capture once, replay with
    changed top-k contents, and stay bit-exact vs the per-layer path."""
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size = 8, 4, 256, 64
    mask = [True, False, False]
    params = {0: (2, 0), 1: (2, 1), 2: (2, 2)}
    md, _, _ = _make_group_remap_metadata(
        mask, params, num_tokens, num_requests, num_topk, block_size, device
    )
    struct = md._ensure_group_remap_struct()
    leader = 0
    layer_ids = struct["group_layer_ids"][leader]
    scale = struct["group_scale"][leader]

    topk = _make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=1)

    # Warmup on a side stream, then capture the grouped remap.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        transform_local_topk_and_prepare_pool_view_grouped(
            topk, md, layer_ids, scale, is_generation=True
        )
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        batched = transform_local_topk_and_prepare_pool_view_grouped(
            topk, md, layer_ids, scale, is_generation=True
        )

    for seed in (2, 3):
        topk.copy_(_make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        for local_idx in range(len(mask)):
            baseline, _ = transform_local_topk_and_prepare_pool_view(
                topk, md, local_idx, is_generation=True
            )
            assert torch.equal(batched[struct["slot_of"][local_idx]], baseline), (
                f"layer {local_idx} diverged on graph replay (seed={seed})"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_remap_batched_cleared_per_step():
    """The leader-written batch must not survive a forward boundary: after the
    per-step cache invalidation, a follower reached before its leader falls back
    to the per-layer path instead of consuming a previous step's stale batch."""
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size = 8, 4, 128, 64
    mask = [True, False]  # leader 0, follower 1
    params = {0: (2, 0), 1: (2, 1)}
    md, _, _ = _make_group_remap_metadata(
        mask, params, num_tokens, num_requests, num_topk, block_size, device
    )
    leader = _make_group_remap_backend(indexer=object(), local_idx=0)
    follower = _make_group_remap_backend(indexer=None, local_idx=1)

    def per_layer(idx, topk):
        out, _ = transform_local_topk_and_prepare_pool_view(topk, md, idx, is_generation=True)
        return out

    # Forward 1: leader then follower.
    md._invalidate_pool_view_cache()  # step boundary
    topk1 = _make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=1)
    leader._grouped_remap_topk_to_global(topk1, md, 0, True)
    assert 0 in md._group_remap_batched
    f1 = follower._grouped_remap_topk_to_global(topk1, md, 1, True)
    assert torch.equal(f1, per_layer(1, topk1))

    # Forward 2: the step boundary must have dropped forward 1's batch, so a
    # follower reached before its leader falls back (None) rather than returning
    # forward 1's now-stale indices (same shape, so only the clear catches it).
    md._invalidate_pool_view_cache()
    assert md._group_remap_batched == {}
    topk2 = _make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=2)
    assert follower._grouped_remap_topk_to_global(topk2, md, 1, True) is None
    # Once the leader runs in forward 2, the follower gets forward-2 data.
    leader._grouped_remap_topk_to_global(topk2, md, 0, True)
    assert torch.equal(
        follower._grouped_remap_topk_to_global(topk2, md, 1, True), per_layer(1, topk2)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_remap_follower_shape_guard():
    """A follower whose top-k shape does not match the cached batch falls back to
    the per-layer path instead of returning a mismatched/out-of-range slice."""
    device = torch.device("cuda")
    num_requests, block_size = 4, 64
    mask = [True, False]
    params = {0: (2, 0), 1: (2, 1)}
    md, _, _ = _make_group_remap_metadata(mask, params, 8, num_requests, 256, block_size, device)
    md._invalidate_pool_view_cache()
    leader = _make_group_remap_backend(indexer=object(), local_idx=0)
    follower = _make_group_remap_backend(indexer=None, local_idx=1)

    # Leader caches a batch for a width-256 top-k.
    topk_wide = _make_group_remap_topk(8, 256, block_size, device, seed=1)
    leader._grouped_remap_topk_to_global(topk_wide, md, 0, True)
    assert 0 in md._group_remap_batched

    # A follower arriving with a different-width top-k must not read the stale
    # batch -> falls back (None).
    topk_narrow = _make_group_remap_topk(8, 128, block_size, device, seed=2)
    assert follower._grouped_remap_topk_to_global(topk_narrow, md, 1, True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_remap_orchestration_cuda_graph():
    """Capture the real leader-store / follower-read orchestration
    (`_grouped_remap_topk_to_global`, not just the transform helper) into a
    graph, replay with changed contents, and stay bit-exact vs the per-layer
    path for every member."""
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size = 8, 4, 256, 64
    mask = [True, False, False]
    params = {0: (2, 0), 1: (2, 1), 2: (2, 2)}
    md, _, _ = _make_group_remap_metadata(
        mask, params, num_tokens, num_requests, num_topk, block_size, device
    )
    backends = [
        _make_group_remap_backend(indexer=(object() if mask[i] else None), local_idx=i)
        for i in range(len(mask))
    ]

    # The group struct is intentionally not built during capture, so build it
    # eagerly first; a static top-k buffer feeds the captured kernels.
    md._ensure_group_remap_struct()
    topk = _make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=1)

    def run_all():
        return [
            backends[i]._grouped_remap_topk_to_global(topk, md, i, True) for i in range(len(mask))
        ]

    # Warmup on a side stream.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_all()
    torch.cuda.current_stream().wait_stream(s)

    md._group_remap_batched.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = run_all()
    # Every member took the grouped path (leader computed, followers read a slice).
    assert all(o is not None for o in outs)

    for seed in (2, 3):
        topk.copy_(_make_group_remap_topk(num_tokens, num_topk, block_size, device, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        for i in range(len(mask)):
            baseline, _ = transform_local_topk_and_prepare_pool_view(
                topk, md, i, is_generation=True
            )
            assert torch.equal(outs[i], baseline), f"layer {i} diverged on replay (seed={seed})"


def test_dsa_cache_manager_v2_respects_shared_indexer_layer_mask():
    """V2 registers INDEX_KEY storage only for layers that own an indexer."""
    num_layers = 3
    head_dim = 128
    tokens_per_block = 16
    pretrained_config = SimpleNamespace(
        num_hidden_layers=num_layers,
        index_topk_pattern=["F", "S", "F"],
    )
    sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=head_dim)
    model_config = ModelConfig(sparse_attention_config=sparse_config)
    assert (
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(use_kv_cache_manager_v2=True),
        )
        is DSACacheManagerV2
    )

    cache_manager, _ = create_dsa_cache_manager(
        batch_size=2,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=64,
        num_layers=num_layers,
        use_kv_cache_manager_v2=True,
        pretrained_config=pretrained_config,
    )

    try:
        assert cache_manager.indexer_k_cache_local_layer_mask == [True, False, True]
        assert cache_manager.indexer_k_cache_page_scale == 2
        assert cache_manager.get_indexer_k_cache_buffers(0).shape == (
            cache_manager.blocks_in_primary_pool * cache_manager.indexer_k_cache_page_scale,
            tokens_per_block,
            1,
            head_dim + 4,
        )

        indexer_bytes_per_token = head_dim + 4
        has_indexer_buffers = []
        for local_layer_idx in range(num_layers):
            layer_config = cache_manager.kv_cache_manager_py_config.layers[local_layer_idx]
            has_indexer_buffers.append(
                any(buffer.role == Role.INDEX_KEY for buffer in layer_config.buffers)
            )
        assert has_indexer_buffers == [True, False, True]

        key_bytes = sum(
            cache_manager.get_layer_bytes_per_token(local_layer_idx, Role.KEY)
            for local_layer_idx in range(num_layers)
        )
        expected_cache_bytes = key_bytes + 2 * indexer_bytes_per_token
        assert cache_manager.get_cache_bytes_per_token() == expected_cache_bytes
        with pytest.raises(AssertionError, match="shared-indexer layer"):
            cache_manager.get_indexer_k_cache_buffers(1)
    finally:
        cache_manager.shutdown()


def test_dsa_cache_manager_v2_remaps_indexer_after_empty_layers() -> None:
    """Keep global buffer access aligned after masked and empty layers are removed."""
    head_dim = 128
    tokens_per_block = 16
    layer_mask = [False, True, True, True, True, True, True]
    pretrained_config = SimpleNamespace(
        num_hidden_layers=len(layer_mask),
        index_topk_pattern=["F", "S", "F", "S", "F", "S", "F"],
    )
    # Layer 0 is masked out before cache construction. Empty shared-indexer
    # layers 1 and 3 must then be removed without shifting the surviving roles.
    cache_manager = DSACacheManagerV2(
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=64,
            host_cache_size=0,
        ),
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        num_layers=sum(layer_mask),
        num_kv_heads=[1, 0, 1, 0, 1, 1, 1],
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=64,
        max_batch_size=1,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        layer_mask=layer_mask,
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=head_dim),
        pretrained_config=pretrained_config,
    )

    try:
        retained_layers = [2, 4, 5, 6]
        indexer_mask = [True, True, False, True]
        assert cache_manager.num_layers == len(layer_mask)
        assert cache_manager.pp_layers == retained_layers
        assert cache_manager.num_local_layers == len(retained_layers)
        assert cache_manager.layer_offsets == {2: 0, 4: 1, 5: 2, 6: 3}
        assert cache_manager.indexer_k_cache_local_layer_mask == indexer_mask
        assert cache_manager.indexer_k_cache_page_scale == sum(indexer_mask)

        indexer_bytes_per_token = head_dim + 4
        key_bytes_per_token = head_dim * 2
        primary_pool = cache_manager.get_unique_primary_pool()
        indexer_addresses = []
        for local_layer_idx, global_layer_idx in enumerate(retained_layers):
            has_indexer = indexer_mask[local_layer_idx]
            layer_config = cache_manager.kv_cache_manager_py_config.layers[local_layer_idx]
            assert int(layer_config.layer_id) == local_layer_idx
            assert {buffer.role for buffer in layer_config.buffers} == (
                {Role.KEY, Role.INDEX_KEY} if has_indexer else {Role.KEY}
            )
            assert cache_manager.get_layer_bytes_per_token(local_layer_idx, Role.ALL) == (
                key_bytes_per_token + (indexer_bytes_per_token if has_indexer else 0)
            )

            key = cache_manager.get_buffers(global_layer_idx)
            assert key.data_ptr() == int(
                cache_manager.impl.get_mem_pool_base_address(
                    local_layer_idx, Role.KEY, PageIndexMode.SHARED
                )
            )
            key[0, 0, 0, 0, 0] = global_layer_idx
            assert primary_pool[0, local_layer_idx, 0, 0].item() == global_layer_idx
            if has_indexer:
                indexer = cache_manager.get_indexer_k_cache_buffers(global_layer_idx)
                assert indexer.shape[1:] == (tokens_per_block, 1, indexer_bytes_per_token)
                assert indexer.data_ptr() == int(
                    cache_manager.impl.get_mem_pool_base_address(
                        local_layer_idx, Role.INDEX_KEY, PageIndexMode.SHARED
                    )
                )
                indexer_addresses.append(indexer.data_ptr())
                indexer[0, 0, 0, 0] = global_layer_idx
            else:
                with pytest.raises(AssertionError, match="shared-indexer layer"):
                    cache_manager.get_indexer_k_cache_buffers(global_layer_idx)

        assert len(set(indexer_addresses)) == sum(indexer_mask)
        for global_layer_idx in (2, 4, 6):
            indexer = cache_manager.get_indexer_k_cache_buffers(global_layer_idx)
            assert indexer[0, 0, 0, 0].item() == global_layer_idx
        for global_layer_idx in (0, 1, 3):
            with pytest.raises(KeyError):
                cache_manager.get_buffers(global_layer_idx)
            with pytest.raises(KeyError):
                cache_manager.get_indexer_k_cache_buffers(global_layer_idx)
    finally:
        cache_manager.shutdown()


def create_indexer(sparse_attn_config, layer_idx=0, pretrained_config=None, compress_ratio=1):
    """Create a test indexer using checkpoint-derived parameters and an explicit pooling ratio."""
    # Create RopeParams
    rope_params = RopeParams(
        dim=64,  # qk_rope_head_dim
        theta=10000.0,
        max_positions=4096,
    )

    # Create PositionalEmbeddingParams with required 'type' argument
    pos_embd_params = PositionalEmbeddingParams(
        type=PositionEmbeddingType.rope_gpt_neox, rope=rope_params, is_neox=True
    )

    # Create MLAParams
    class MLAParams:
        """Mock MLA parameters for indexer creation."""

        def __init__(self, head_dim):
            """Initialize MLA params with example hidden size and lora rank."""
            self.hidden_size = 4096  # Example hidden size
            self.q_lora_rank = 512  # Example q_lora_rank
            self.qk_rope_head_dim = 64

    sparse_params = sparse_attn_config.to_sparse_params(pretrained_config=pretrained_config)
    mla_params = MLAParams(sparse_params.index_head_dim)

    # Mock RotaryEmbedding since we're only testing cache management, not rope functionality
    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.RotaryEmbedding"
    ) as mock_rope:
        # Create a mock instance with a simple forward method
        mock_rope_instance = Mock()
        mock_rope_instance.forward = Mock(side_effect=lambda pos_ids, tensors: tensors)
        mock_rope.return_value = mock_rope_instance

        indexer = Indexer(
            quant_config=None,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            skip_create_weights_in_init=True,  # Skip weight creation for test
            sparse_params=sparse_params,
            dtype=torch.bfloat16,
            compress_ratio=compress_ratio,
            layer_idx=layer_idx,
        )

    return indexer


def _calc_diff(x: torch.Tensor, y: torch.Tensor):
    """Return a global difference metric for unit tests.

    DeepGEMM kernels on Blackwell/B200 currently exhibit noticeable per-element
    error, causing ``torch.testing.assert_close`` to fail.  Instead of checking
    every element, we compute a cosine-style similarity over the whole tensor
    and report ``1 - sim``.  Once kernel accuracy improves this helper can be
    removed.
    """

    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("compress_ratio", [1, 4])
def test_deepgemm_fp8_mqa_logits_basic(compress_ratio):
    """
    Basic test for deepgemm.fp8_mqa_logits kernel.
    Tests the disable_cp path with simple validation.
    """
    torch.manual_seed(0)

    num_heads, head_dim = 64, 128
    seq_len = 2048
    seq_len_kv = 4096
    seq_len_kv_compressed = seq_len_kv // compress_ratio
    # [seq_len, num_heads, head_dim]
    q = torch.randn(
        seq_len,
        num_heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    # [seq_len_kv, head_dim] -> num_head = 1
    kv = torch.randn(
        seq_len_kv_compressed,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    # [seq_len, num_heads]
    weights = torch.randn(
        seq_len,
        num_heads,
        device="cuda",
        dtype=torch.float32,
    )
    # ks[i] -> ke[i] for each q[i]
    ks, ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens=torch.tensor([seq_len], dtype=torch.int, device="cuda"),
        num_contexts=1,
        num_ctx_tokens=seq_len,
        cached_token_lens=torch.tensor([512], dtype=torch.int, device="cuda"),
        kv_lens=torch.tensor([seq_len_kv_compressed], dtype=torch.int, device="cuda"),
        compress_ratio=compress_ratio,
    )

    # Convert to FP8
    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8 = DSAVanillaIndexer.quantize_fp8(kv, (0,))
    logits = deep_gemm.fp8_mqa_logits(q_fp8, kv_fp8, weights, ks, ke)  # -> [seq_len, seq_len_kv]

    # Basic sanity checks
    assert logits.shape == (seq_len, seq_len_kv_compressed), (
        f"Expected shape ({seq_len}, {seq_len_kv_compressed}), got {logits.shape}"
    )
    assert logits.dtype == torch.float32, f"Expected dtype torch.float32, got {logits.dtype}"

    ref_logits = mqa_logits(
        q=q,
        kv=kv,
        weights=weights,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )

    ref_neginf_mask = ref_logits == float("-inf")
    neginf_mask = logits == float("-inf")
    assert torch.equal(neginf_mask, ref_neginf_mask)

    ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
    logits = logits.masked_fill(neginf_mask, 0)

    diff = _calc_diff(logits, ref_logits)
    assert diff < 1e-3, f"{diff=}"  # check for cosine similarity
    check_accuracy(
        logits, ref_logits, atol=1e-2, rtol=2e-1, percent=0.9
    )  # double check for per-element similarity


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("seq_len_kv", [1027, 4099])
def test_deepgemm_prefill_logits_pass_selfsampling_format_gate(seq_len_kv):
    """The self-sampling GVR prefill engine engages only while DeepGEMM keeps
    a float4-aligned row stride on odd-width logits; an exact-width producer
    would silently route every such tile back to radix."""
    torch.manual_seed(0)
    num_heads, head_dim, seq_len = 64, 128, 64
    q = torch.randn(seq_len, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(seq_len_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(seq_len, num_heads, device="cuda", dtype=torch.float32)
    ks = torch.zeros(seq_len, dtype=torch.int32, device="cuda")
    ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="cuda")
    kv_fp8 = DSAVanillaIndexer.quantize_fp8(kv, (0,), use_ue8m0=False)

    logits = deep_gemm.fp8_mqa_logits(
        q.to(torch.float8_e4m3fn), kv_fp8, weights, ks, ke, clean_logits=False
    )

    assert logits.shape == (seq_len, seq_len_kv)
    top_k = TopK(512, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    assert top_k._selfsampling_prefill_ok(logits), (logits.dtype, tuple(logits.stride()))


def _create_mock_metadata(
    request_ids,
    batch_size,
    num_contexts,
    num_generations,
    seq_lens,
    kv_lens,
    num_cached_tokens,
    cache_manager,
    num_ctx_tokens,
    num_tokens,
    indexer_max_chunk_size=8194,
    max_draft_tokens=0,
    enable_context_mla_with_cached_kv=False,
    index_topk=2048,
    enable_indexer_skip=False,
    use_cute_dsl_paged_mqa_logits=None,
    compress_ratio=1,
    indexer_head_dim=128,
    max_num_tokens=8192,
):
    """Helper to create mock metadata for testing."""
    if use_cute_dsl_paged_mqa_logits is None:
        # Match the indexer built from the config default: the buffer layout
        # (separate full-next_n schedule) differs between the two kernels.
        use_cute_dsl_paged_mqa_logits = resolve_cute_dsl_paged_mqa_logits(
            DeepSeekSparseAttentionConfig.model_fields["use_cute_dsl_paged_mqa_logits"].default
        )

    class MockKVCacheParams:
        """Mock KV cache parameters holding per-sequence cached token counts."""

        def __init__(self):
            """Initialize with the provided num_cached_tokens."""
            self.num_cached_tokens_per_seq = num_cached_tokens

    class MockMetadata(DSAtrtllmAttentionMetadata):
        """Mock DSA attention metadata for unit testing indexer operations."""

        def __init__(self, cache_manager: DSACacheManager | DSACacheManagerV2) -> None:
            """Initialize mock metadata with buffers, block tables, and indexer state.

            `cache_manager` is a parameter rather than a capture of the enclosing
            variable: a capture puts it in a closure cell reachable from the class
            object, which is always part of a reference cycle, so only the cyclic
            GC would free the manager -- on whatever thread runs the collection,
            which need not have a CUDA context.
            """
            self.num_sms = deep_gemm.get_num_sms()
            self.max_num_tokens = max_num_tokens
            self.request_ids = request_ids
            self.num_contexts = num_contexts
            self.num_generations = num_generations
            self._num_seqs = num_contexts + num_generations
            self.max_num_sequences = batch_size
            self.max_draft_tokens = max_draft_tokens
            self.sparse_metadata_params = SimpleNamespace(
                use_cute_dsl_paged_mqa_logits=use_cute_dsl_paged_mqa_logits,
                q_split_threshold=DeepSeekSparseAttentionConfig.model_fields[
                    "q_split_threshold"
                ].default,
            )
            self.num_sparse_topk = index_topk
            self._radix_rows_per_sequence = 1 + self.max_draft_tokens
            self._create_radix_aux_buffers(capture_graph=False)
            self.enable_indexer_skip = enable_indexer_skip
            self.indexer_head_dim = indexer_head_dim
            self.indexer_quant_block_size = 128
            self.compress_ratios = [compress_ratio]
            # Keep seq_lens on CPU for split_prefill_chunks and other CPU operations
            # CUDA kernels will convert to CUDA as needed
            self.seq_lens = seq_lens.cpu() if seq_lens.is_cuda else seq_lens
            self.kv_lens = kv_lens
            self.kv_cache_params = MockKVCacheParams()
            self.kv_cache_manager = cache_manager
            # Effective tokens-per-block for the indexer k-cache slot mapping,
            # mirroring DSAtrtllmAttentionMetadata.__post_init__ (dsa.py).
            tpb = self.kv_cache_manager.tokens_per_block
            self._indexer_compress_ratio = _select_indexer_compress_ratio(self.compress_ratios)
            if hasattr(self.kv_cache_manager, "compressed_block_sizes"):
                tpb = tpb // _effective_compress_ratio_divisor(self._indexer_compress_ratio)
            self._tokens_per_block = tpb
            self.kv_lens_cuda_runtime = kv_lens.cuda()
            self.indexer_k_cache_block_offsets = torch.zeros(
                [batch_size, self.kv_cache_manager.max_blocks_per_seq],
                device="cuda",
                dtype=torch.int32,
            )
            self.host_indexer_k_cache_block_offsets = torch.zeros_like(
                self.indexer_k_cache_block_offsets,
                device="cpu",
                pin_memory=True,
            )
            block_ids = self.kv_cache_manager.get_batch_cache_indices(request_ids)
            for i in range(len(block_ids)):
                self.host_indexer_k_cache_block_offsets[i, : len(block_ids[i])] = torch.tensor(
                    block_ids[i], dtype=torch.int32
                )
            self.indexer_k_cache_block_offsets[:batch_size].copy_(
                self.host_indexer_k_cache_block_offsets[:batch_size], non_blocking=True
            )

            self.slot_mapping_fp8 = torch.zeros((num_tokens,), device="cuda", dtype=torch.int64)
            self.slot_mapping_scale = torch.zeros((num_tokens,), device="cuda", dtype=torch.int64)
            self.scheduler_metadata_buffer = torch.zeros(
                (self.num_sms + 1, 2), device="cuda", dtype=torch.int32
            )
            # DSL needs the next_n=1 schedule preserved (kNumNextNAtoms=1),
            # so allocate a separate buffer for the full-next_n schedule.
            # DeepGEMM expects the full-next_n schedule in
            # `scheduler_metadata_buffer` itself (the alias makes
            # `Indexer.prepare()`'s second populate overwrite the first).
            if use_cute_dsl_paged_mqa_logits:
                self.scheduler_metadata_buffer_full_next_n = torch.zeros(
                    (self.num_sms + 1, 2), device="cuda", dtype=torch.int32
                )
            else:
                self.scheduler_metadata_buffer_full_next_n = self.scheduler_metadata_buffer
            # Pre-allocated 2D kv_lens buffer for the DeepGEMM 2D context_lens API.
            self.kv_lens_cuda_2d = torch.zeros(
                (self.num_seqs, 1 + self.max_draft_tokens), device="cuda", dtype=torch.int32
            )
            if num_generations > 0:
                gen_kv_lens = (
                    kv_lens[num_contexts : num_contexts + num_generations].cuda().to(torch.int32)
                )
                next_n_cap = 1 + self.max_draft_tokens
                self.kv_lens_cuda_2d[:num_generations, :next_n_cap].copy_(
                    gen_kv_lens.unsqueeze(-1).expand(-1, next_n_cap)
                )
            self.cu_seqlen_ks = torch.zeros((num_tokens,), device="cuda", dtype=torch.int32)
            self.cu_seqlen_ke = torch.zeros((num_tokens,), device="cuda", dtype=torch.int32)
            self.ctx_kv_offsets = torch.zeros((num_tokens, 1), device="cuda", dtype=torch.int32)
            self.gen_kv_offsets = torch.zeros((num_tokens, 1), device="cuda", dtype=torch.int32)
            self.host_slot_mapping_fp8 = torch.zeros_like(
                self.slot_mapping_fp8, device="cpu", pin_memory=True
            )
            self.host_slot_mapping_scale = torch.zeros_like(
                self.slot_mapping_scale, device="cpu", pin_memory=True
            )
            self.host_ctx_kv_indptr = torch.zeros(
                (num_contexts + 1,), device="cpu", pin_memory=True, dtype=torch.int64
            )
            self.host_gen_kv_indptr = torch.zeros(
                (num_generations + 1,), device="cpu", pin_memory=True, dtype=torch.int64
            )
            # Add host_ctx_cached_token_indptr for prepare_one_prefill_chunk
            self.host_ctx_cached_token_indptr = torch.zeros(
                (num_contexts + 1,), device="cpu", pin_memory=True, dtype=torch.int64
            )
            self._num_ctx_tokens = num_ctx_tokens
            self._num_tokens = num_tokens
            self.num_gen_tokens = num_tokens - num_ctx_tokens
            # Also set private attributes used by DSAtrtllmAttentionMetadata
            self._num_contexts = num_contexts
            self._num_generations = num_generations
            self._num_ctx_tokens = num_ctx_tokens
            self._num_tokens = num_tokens

            torch.cumsum(
                kv_lens[:num_contexts],
                dim=0,
                dtype=torch.int64,
                out=self.host_ctx_kv_indptr[1 : num_contexts + 1],
            )
            torch.cumsum(
                kv_lens[num_contexts : num_contexts + num_generations],
                dim=0,
                dtype=torch.int64,
                out=self.host_gen_kv_indptr[1 : num_generations + 1],
            )
            # Compute host_ctx_cached_token_indptr from num_cached_tokens
            if num_contexts > 0:
                cached_lens = torch.tensor(num_cached_tokens[:num_contexts], dtype=torch.int64)
                torch.cumsum(
                    cached_lens,
                    dim=0,
                    dtype=torch.int64,
                    out=self.host_ctx_cached_token_indptr[1 : num_contexts + 1],
                )

            # Add indexer-specific attributes
            self.indexer_max_chunk_size = indexer_max_chunk_size
            self.indexer_prefill_chunks = None

            self.enable_context_mla_with_cached_kv = enable_context_mla_with_cached_kv

            # Add runtime_features for chunked prefill detection
            class RuntimeFeatures:
                """Mock runtime features for chunked prefill detection."""

                def __init__(self):
                    """Initialize runtime features from outer scope parameters."""
                    self.chunked_prefill = enable_context_mla_with_cached_kv
                    self.cache_reuse = False
                    self.has_speculative_draft_tokens = False
                    self.chunk_size = 512
                    self.chunked_prefill_buffer_batch_size = 4

            self.runtime_features = RuntimeFeatures()

            # Add expanded buffers for MTP support. Mirrors the production gate in
            # DSAtrtllmAttentionMetadata.prepare_for_spec_decode: sm100+ DeepGEMM
            # runs a native next_n for any MTP depth, so only sm90 expands. The DSL
            # kernel supports arbitrary next_n natively, so it never needs expansion.
            self.use_expanded_buffers_for_mtp = (
                not use_cute_dsl_paged_mqa_logits
                and self.max_draft_tokens > 1
                and get_sm_version() == 90
            )
            self.kv_lens_expanded_cuda = torch.zeros(
                (self.num_seqs * (1 + self.max_draft_tokens),), device="cuda", dtype=torch.int32
            )
            self.kv_lens_expanded_host = torch.zeros_like(
                self.kv_lens_expanded_cuda, device="cpu", pin_memory=True
            )
            self.block_table_expanded = torch.zeros(
                (
                    self.num_seqs * (1 + self.max_draft_tokens),
                    self.kv_cache_manager.max_blocks_per_seq,
                ),
                device="cuda",
                dtype=torch.int32,
            )
            self.host_block_table_expanded = torch.zeros_like(
                self.block_table_expanded, device="cpu", pin_memory=True
            )
            self.scheduler_metadata_buffer_expanded = torch.zeros(
                (self.num_sms + 1, 2), device="cuda", dtype=torch.int32
            )
            if self.max_draft_tokens == 3:
                self.scheduler_metadata_buffer_mtp3 = torch.zeros(
                    (self.num_sms // 2 + 1, 2), device="cuda", dtype=torch.int32
                )
            if self.use_expanded_buffers_for_mtp:
                gen_kv_lens = kv_lens[num_contexts : self.num_seqs]
                gen_kv_lens_expanded = torch.stack(
                    [gen_kv_lens] * (1 + self.max_draft_tokens), dim=0
                )
                gen_kv_lens_expanded = gen_kv_lens_expanded.transpose(0, 1).contiguous().flatten()
                self.kv_lens_expanded_host[: self.num_gen_tokens].copy_(gen_kv_lens_expanded)
                self.kv_lens_expanded_cuda[: self.num_gen_tokens].copy_(
                    self.kv_lens_expanded_host[: self.num_gen_tokens], non_blocking=True
                )

                if self.kv_cache_manager is not None:
                    block_ids = self.kv_cache_manager.get_batch_cache_indices(self.request_ids)
                    gen_block_ids = block_ids[self.num_contexts :]
                    if len(gen_block_ids) > 0:
                        # Find max length and create padded tensor
                        max_len = max(len(bid) for bid in gen_block_ids)
                        gen_block_tensor = self.host_indexer_k_cache_block_offsets[
                            self.num_contexts : self.num_seqs, :max_len
                        ]
                        expanded_blocks = gen_block_tensor.repeat_interleave(
                            1 + self.max_draft_tokens, dim=0
                        )
                        self.host_block_table_expanded[: self.num_gen_tokens, :max_len].copy_(
                            expanded_blocks, non_blocking=True
                        )
                        self.block_table_expanded[: self.num_gen_tokens].copy_(
                            self.host_block_table_expanded[: self.num_gen_tokens], non_blocking=True
                        )

            # Add skip indexer attributes
            self.topk_indices_buffer = torch.zeros(
                (num_tokens, self.num_sparse_topk), device="cuda", dtype=torch.int32
            )

            if self.num_contexts > 0 and self.enable_indexer_skip:
                self.skip_indexer_for_ctx_reqs = (
                    kv_lens[: self.num_contexts].max().item() <= self.num_sparse_topk
                )
            else:
                self.skip_indexer_for_ctx_reqs = False

            if self.num_generations > 0 and self.enable_indexer_skip:
                self.max_draft_tokens + 1
                self.skip_indexer_for_gen_reqs = (
                    kv_lens[self.num_contexts : self.num_seqs].max().item() <= self.num_sparse_topk
                )
            else:
                self.skip_indexer_for_gen_reqs = False
            self.prepare_dense_topk_indices(self.kv_lens_cuda_runtime, device=True)

        @property
        def num_seqs(self) -> int:
            """
            The number of sequences in the batch.
            """
            return self._num_seqs

    return MockMetadata(cache_manager)


@pytest.mark.cpu_only
@pytest.mark.parametrize("disabled_ratio", [0, 1])
def test_indexer_compress_ratio_zero_or_one_means_uncompressed(disabled_ratio):
    metadata = object.__new__(DSAtrtllmAttentionMetadata)
    metadata.kv_cache_manager = Mock()
    metadata.kv_cache_manager.max_seq_len = 4096

    kv_lens = torch.tensor([0, 1, 128, 4096], dtype=torch.int32)
    metadata._indexer_compress_ratio = disabled_ratio
    assert torch.equal(metadata.get_indexer_kv_lens(kv_lens), kv_lens)
    assert metadata.get_indexer_max_seq_len() == 4096

    metadata._indexer_compress_ratio = 4
    assert torch.equal(metadata.get_indexer_kv_lens(kv_lens), kv_lens // 4)
    assert metadata.get_indexer_max_seq_len() == 1024


def validate_topk_indices(topk_indices_0, topk_indices_1, total_tokens):
    """
    Validate the similarity between two topk indices.
    """
    num_exact_matches = 0
    total_similarity = 0.0
    min_similarity = 1.0

    for token_idx in range(total_tokens):
        valid_0 = topk_indices_0[token_idx][topk_indices_0[token_idx] != -1]
        valid_1 = topk_indices_1[token_idx][topk_indices_1[token_idx] != -1]

        if torch.equal(valid_0, valid_1):
            num_exact_matches += 1
            similarity = 1.0
            total_similarity += similarity
        else:
            valid_0_set = set(valid_0.cpu().tolist())
            valid_1_set = set(valid_1.cpu().tolist())
            intersection = len(valid_0_set & valid_1_set)
            union = len(valid_0_set | valid_1_set)
            similarity = intersection / union if union > 0 else 0.0
            total_similarity += similarity

        # Track min similarity
        min_similarity = min(min_similarity, similarity)

    return num_exact_matches, total_similarity, min_similarity


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
def test_recompute_slot_mappings_matches_prepare_with_cached_tokens(dsa_cache_manager):
    """Recompute slot mappings without re-running full Indexer.prepare()."""
    head_dim = 128
    block_size = 64
    request_ids = [0, 1]
    cached_tokens = [64, 128]
    seq_lens = torch.tensor([32, 4], dtype=torch.int32)
    kv_lens = torch.tensor([96, 132], dtype=torch.int32)
    num_ctx_tokens = seq_lens[0].item()
    num_tokens = seq_lens.sum().item()

    cache_manager, _ = dsa_cache_manager(
        batch_size=len(request_ids),
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=256,
        num_layers=1,
    )
    cache_manager.add_dummy_requests(request_ids, kv_lens.tolist(), is_gen=False)
    metadata = _create_mock_metadata(
        request_ids,
        len(request_ids),
        num_contexts=1,
        num_generations=1,
        seq_lens=seq_lens,
        kv_lens=kv_lens,
        num_cached_tokens=cached_tokens,
        cache_manager=cache_manager,
        num_ctx_tokens=num_ctx_tokens,
        num_tokens=num_tokens,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata)
    expected_fp8 = metadata.slot_mapping_fp8[:num_tokens].clone()
    expected_scale = metadata.slot_mapping_scale[:num_tokens].clone()

    metadata.host_slot_mapping_fp8.zero_()
    metadata.host_slot_mapping_scale.zero_()
    metadata.slot_mapping_fp8.zero_()
    metadata.slot_mapping_scale.zero_()
    Indexer.recompute_slot_mappings(metadata)

    torch.testing.assert_close(metadata.slot_mapping_fp8[:num_tokens], expected_fp8)
    torch.testing.assert_close(metadata.slot_mapping_scale[:num_tokens], expected_scale)


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
def test_indexer_k_cache_scatter_custom_op(dsa_cache_manager):
    """
    Direct comparison: CUDA kernel vs Python reference for k_cache scatter.

    This test ensures the new CUDA kernel indexer_k_cache_scatter_op produces
    exactly the same results as the Python scatter implementation.
    """
    torch.manual_seed(123)

    # Test parameters
    head_dim = 128
    block_size = 64
    batch_size = 3
    num_tokens = 96  # 3 requests × 32 tokens each
    max_seq_len = 512

    # Use different layers for CUDA vs Python to test non-contiguous handling
    layer_idx_cuda = 1
    layer_idx_python = 2

    # Create cache manager with multiple layers
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_seq_len,
        num_layers=3,
    )  # Multi-layer pool for non-contiguous test

    # Allocate blocks
    request_ids = list(range(batch_size))
    tokens_per_req = [32, 32, 32]
    cache_manager.add_dummy_requests(request_ids, tokens_per_req, is_gen=False)

    # Create metadata
    metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=torch.tensor(tokens_per_req, dtype=torch.int32),
        kv_lens=torch.tensor(tokens_per_req, dtype=torch.int32),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=num_tokens,
        num_tokens=num_tokens,
        indexer_head_dim=head_dim,
    )

    from tensorrt_llm._torch.attention.backends.sparse.dsa import Indexer

    Indexer.prepare(metadata)

    # Generate test data
    k_original = torch.randn((num_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_original)

    # Prepare byte-level data for the Python reference path
    scale_size = k_scale.shape[1] * 4
    k_fp8_bytes = k_fp8.view(-1).view(torch.uint8).view(num_tokens, head_dim)
    k_scale_flat = k_scale.view(-1)
    if k_scale_flat.stride(-1) != 1:
        k_scale_flat = torch.as_strided(
            k_scale_flat.contiguous(), size=(k_scale_flat.numel(),), stride=(1,)
        )
    k_scale_bytes = k_scale_flat.view(torch.uint8).view(num_tokens, scale_size)

    flat_indices_fp8 = metadata.slot_mapping_fp8[:num_tokens]
    flat_indices_scale = metadata.slot_mapping_scale[:num_tokens]

    # ========== Use Different Layers for CUDA vs Python ==========
    # Both get the same input data, but write to different layers
    # Then we extract and compare the outputs from each layer

    # Get k_cache for CUDA path
    k_cache_cuda = cache_manager.get_indexer_k_cache_buffers(layer_idx_cuda)
    k_cache_cuda.zero_()

    # Get k_cache for Python path
    k_cache_python = cache_manager.get_indexer_k_cache_buffers(layer_idx_python)
    k_cache_python.zero_()

    # Use each layer's physical slots so the scatter still exercises strided
    # storage. Metadata addresses the manager's contiguous shared-page views.
    page_scale = cache_manager.indexer_k_cache_page_scale
    k_cache_cuda = k_cache_cuda[::page_scale]
    k_cache_python = k_cache_python[::page_scale]
    assert k_cache_cuda.shape == k_cache_python.shape
    assert not k_cache_cuda.is_contiguous()
    assert not k_cache_python.is_contiguous()
    page_bytes = block_size * (head_dim + scale_size)

    def physical_slot_indices(indices):
        pages = indices // page_bytes
        assert torch.all(pages % page_scale == 0)
        return (pages // page_scale) * page_bytes + indices % page_bytes

    flat_indices_fp8 = physical_slot_indices(flat_indices_fp8)
    flat_indices_scale = physical_slot_indices(flat_indices_scale)

    # Print cache properties
    print("\n=== Cache Properties ===")
    print(f"  CUDA (layer {layer_idx_cuda}):")
    print(f"    Shape: {k_cache_cuda.shape}")
    print(f"    Stride: {k_cache_cuda.stride()}")
    print(f"    is_contiguous: {k_cache_cuda.is_contiguous()}")
    print(f"  Python (layer {layer_idx_python}):")
    print(f"    Shape: {k_cache_python.shape}")
    print(f"    Stride: {k_cache_python.stride()}")
    print(f"    is_contiguous: {k_cache_python.is_contiguous()}")

    # ========== Path 1: CUDA Kernel ==========
    print("\n=== Path 1: CUDA Kernel ===")
    # The op signature now takes the original-dtype tensors (FP8 + float32)
    # and an explicit num_tokens, reinterpreting bytes internally.
    torch.ops.trtllm.indexer_k_cache_scatter_op(
        k_fp8,
        k_scale,
        k_cache_cuda,
        flat_indices_fp8,
        flat_indices_scale,
        num_tokens,
    )
    torch.cuda.synchronize()
    print("✓ CUDA kernel completed")

    # ========== Path 2: Python Reference ==========
    print("\n=== Path 2: Python Reference ===")

    def _unravel_indices(flat_indices, shape):
        """Convert flat indices to multi-dimensional indices for a 4D tensor."""
        d3 = shape[3]
        i3 = flat_indices % d3
        flat_indices = flat_indices // d3
        d2 = shape[2]
        i2 = flat_indices % d2
        flat_indices = flat_indices // d2
        d1 = shape[1]
        i1 = flat_indices % d1
        flat_indices = flat_indices // d1
        i0 = flat_indices
        return i0, i1, i2, i3

    # Scatter FP8 data
    byte_offsets = torch.arange(head_dim, device=k_cache_python.device).unsqueeze(0)
    scatter_indices_fp8 = flat_indices_fp8.unsqueeze(1) + byte_offsets
    scatter_indices_fp8 = _unravel_indices(scatter_indices_fp8, k_cache_python.shape)
    k_cache_python[scatter_indices_fp8] = k_fp8_bytes

    # Scatter scale data
    byte_offsets = torch.arange(scale_size, device=k_cache_python.device).unsqueeze(0)
    scatter_indices_scale = flat_indices_scale.unsqueeze(1) + byte_offsets
    scatter_indices_scale = _unravel_indices(scatter_indices_scale, k_cache_python.shape)
    k_cache_python[scatter_indices_scale] = k_scale_bytes

    # ========== Validation: Byte-for-Byte Comparison ==========
    print("\n=== Validation ===")

    total_bytes = k_cache_cuda.numel()

    # Compare entire cache tensors
    if torch.equal(k_cache_cuda, k_cache_python):
        print("✅ PERFECT MATCH! CUDA and Python produce identical cache")
        print(f"  Total bytes compared: {total_bytes}")
        print(f"  Tokens: {num_tokens}, head_dim: {head_dim}, block_size: {block_size}")
    else:
        # Find differences
        diff_mask = k_cache_cuda != k_cache_python
        num_diffs = diff_mask.sum().item()

        print(
            f"⚠️  Found {num_diffs}/{total_bytes} byte differences ({100 * num_diffs / total_bytes:.4f}%)"
        )

        # Show first few differences
        diff_indices = torch.nonzero(diff_mask.view(-1))[:5]
        for idx in diff_indices:
            flat_idx = idx.item()
            print(
                f"  Byte {flat_idx}: CUDA={k_cache_cuda.reshape(-1)[flat_idx].item()}, "
                f"Python={k_cache_python.reshape(-1)[flat_idx].item()}"
            )

        # Fail the test
        raise AssertionError("CUDA kernel produced different results than Python reference")


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
def test_fp8_k_cache_roundtrip(dsa_cache_manager):
    """Verify FP8 quantization scales survive write/read cycle for multiple requests."""
    torch.manual_seed(42)

    # Setup with 2 requests, each spanning multiple blocks
    batch_size = 2
    head_dim, block_size = 128, 64
    max_seq_len = 512
    num_tokens_per_req = [150, 100]  # Request 0: 3 blocks, Request 1: 2 blocks

    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_seq_len,
        num_layers=1,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=0)

    # Allocate blocks for both requests
    request_ids = [0, 1]
    cache_manager.add_dummy_requests(request_ids, num_tokens_per_req, is_gen=False)

    # Prepare and write data for each request
    total_tokens = sum(num_tokens_per_req)
    metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=torch.tensor(num_tokens_per_req, dtype=torch.int32),
        kv_lens=torch.tensor(num_tokens_per_req, dtype=torch.int32),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_tokens,
        num_tokens=total_tokens,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata)

    # Generate unique patterns for each request and quantize
    k_original = torch.randn((total_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_original)

    # Write to cache
    indexer._update_k_cache(k_fp8, k_scale, metadata)

    # Verify scales for both requests
    cache_flat = cache_manager.indexer_k_cache_pool_per_layer[0]  # [num_blocks, flat_bytes]

    scale_offset = block_size * head_dim  # Scales start after FP8 data
    scale_size = 4  # float32
    original_scales = k_scale.cpu().numpy()

    # Verify scales for all requests
    global_token_idx = 0
    for req_idx, num_tokens in enumerate(num_tokens_per_req):
        for local_token_idx in range(num_tokens):
            # Compute block location
            block_idx_in_seq = local_token_idx // block_size
            pos_in_block = local_token_idx % block_size
            block_id = metadata.host_indexer_k_cache_block_offsets[req_idx, block_idx_in_seq].item()

            # Extract stored scale
            scale_bytes = cache_flat[
                block_id,
                scale_offset + pos_in_block * scale_size : scale_offset
                + (pos_in_block + 1) * scale_size,
            ]
            stored_scale = scale_bytes.view(torch.float32).item()

            # Compare with original
            orig_scale = original_scales[global_token_idx]
            assert abs(orig_scale - stored_scale) < 1e-6, (
                f"Request {req_idx}, token {local_token_idx} (block {block_idx_in_seq}, pos {pos_in_block}): "
                f"scale mismatch (orig={orig_scale:.6f}, stored={stored_scale:.6f})"
            )

            global_token_idx += 1


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
# next_n=5 (MTP-4) exercises the native paged-MQA path on sm100+ (no buffer
# expansion); on sm90 it falls back to the expanded buffers. See
# DSAtrtllmAttentionMetadata.prepare_for_spec_decode.
@pytest.mark.parametrize("batch_size,next_n", [(4, 1), (2, 2), (4, 3), (4, 4), (2, 5)])
@pytest.mark.parametrize(
    "backend",
    [
        "deepgemm",
        pytest.param(
            "dsl",
            marks=pytest.mark.skipif(
                get_sm_version() not in (100, 103),
                reason=f"CuTe DSL FP8 Paged MQA Logits only supports SM 100/103, got SM {get_sm_version()}",
            ),
        ),
    ],
)
@pytest.mark.parametrize("compress_ratio", [1, 4])
def test_indexer_decode_with_paged_kv_cache(
    batch_size,
    next_n,
    backend,
    compress_ratio,
    dsa_cache_manager,
):
    """
    Test FP8 paged KV cache with two-phase workflow and variable context lengths.

    Validates:
    - Variable-length sequences in the same batch
    - Slot mapping computation for non-interleaved FP8 cache layout
    - Vectorized scatter operations for FP8 data and scales
    - Block table management for paged attention
    - Multi-token generation phase (similar to prepare_resources)
    - Kernel accuracy vs reference implementation
    """
    torch.manual_seed(123)
    random.seed(123)

    use_dsl = backend == "dsl"
    heads, head_dim = (32, 128)
    block_size = 64
    avg_context_len = 2048
    num_gen_tokens = next_n  # Number of tokens to generate per sequence
    max_model_len = 4096
    layer_idx = 0

    # Generate variable context lengths per sequence
    context_lens_context = torch.randint(
        int(0.7 * avg_context_len),
        int(1.4 * avg_context_len),
        (batch_size,),
        dtype=torch.int32,
        device="cpu",
    )

    # Final lengths after generation phase
    final_lens = context_lens_context + num_gen_tokens
    final_kv_lens = final_lens // compress_ratio
    num_ctx_kv_tokens = context_lens_context // compress_ratio
    num_gen_kv_tokens = final_kv_lens - num_ctx_kv_tokens
    max_seq_len = final_lens.max().item()
    max_kv_len = final_kv_lens.max().item()
    total_context_tokens = context_lens_context.sum().item()
    total_context_kv_tokens = num_ctx_kv_tokens.sum().item()
    total_gen_kv_tokens = num_gen_kv_tokens.sum().item()

    print("\n=== Test Config ===")
    print(f"  Batch: {batch_size}, Next_N: {next_n}, Heads: {heads}, Head_dim: {head_dim}")
    print(f"  Context lengths: {context_lens_context.tolist()}")
    print(f"  Final lengths: {final_lens.tolist()}")
    print(f"  Final kv lengths: {final_kv_lens.tolist()}")
    print(f"  Max sequence length: {max_seq_len}")
    if compress_ratio != 1:
        print(f"  Compress ratio: {compress_ratio}")

    # Setup: Create cache manager and indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_kv_len,
        num_layers=1,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    # Allocate blocks for all sequences (max final length)
    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(
        request_ids=request_ids,
        token_nums=final_kv_lens.tolist(),
        is_gen=False,
    )

    # Generate test data with variable lengths
    q = torch.randn((batch_size, next_n, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((batch_size * next_n, heads), device="cuda", dtype=torch.float32)
    k_context_bf16 = torch.randn(
        (total_context_kv_tokens, head_dim), device="cuda", dtype=torch.bfloat16
    )
    k_gen_bf16 = torch.randn((total_gen_kv_tokens, head_dim), device="cuda", dtype=torch.bfloat16)

    # Phase 1: Write context tokens (variable per sequence) as FP8
    print("\n=== Phase 1: Context (variable tokens/seq) ===")
    metadata_context = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=context_lens_context.clone(),
        kv_lens=context_lens_context.clone(),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_context_tokens,
        num_tokens=total_context_tokens,
        max_draft_tokens=next_n - 1,
        use_cute_dsl_paged_mqa_logits=use_dsl,
        compress_ratio=compress_ratio,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata_context)

    k_context_fp8, k_context_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_context_bf16)

    indexer._update_k_cache(k_context_fp8, k_context_scale, metadata_context)
    print(f"✓ Wrote {total_context_kv_tokens} FP8 context tokens to cache")

    # Phase 2: Write generation tokens (next_n per sequence) as FP8
    # Similar to prepare_resources: add_token() for each new token
    print(f"\n=== Phase 2: Generation ({num_gen_tokens} tokens/seq) ===")
    metadata_gen = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=0,
        num_generations=batch_size,
        seq_lens=torch.tensor([num_gen_tokens] * batch_size, dtype=torch.int32, device="cpu"),
        kv_lens=final_lens.clone(),
        num_cached_tokens=context_lens_context.tolist(),
        cache_manager=cache_manager,
        num_ctx_tokens=0,
        num_tokens=batch_size * num_gen_tokens,
        max_draft_tokens=next_n - 1,
        use_cute_dsl_paged_mqa_logits=use_dsl,
        compress_ratio=compress_ratio,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata_gen)

    k_gen_fp8, k_gen_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_gen_bf16)
    indexer._update_k_cache(k_gen_fp8, k_gen_scale, metadata_gen)
    print(f"✓ Wrote {total_gen_kv_tokens} FP8 generation tokens to cache")

    # Run kernel: FP8 paged MQA with actual cache
    print("\n=== Kernel Execution ===")
    kv_cache_fp8_pool = cache_manager.get_indexer_k_cache_buffers(layer_idx)
    q_fp8 = q.to(torch.float8_e4m3fn)

    if not metadata_gen.use_expanded_buffers_for_mtp:
        q_fp8 = q_fp8
        # New DeepGEMM 2D context_lens API: shape (batch_size, next_n).
        context_lens = metadata_gen.kv_lens_cuda_2d[0:batch_size, 0:next_n].contiguous()
        block_table = metadata_gen.indexer_k_cache_block_offsets[0:batch_size]
        # The upgraded DeepGEMM paged MQA logits kernel picks
        # num_kv_multicast=1 on SM100 for every next_n it supports
        # (verified by the _schedule_meta_size assertion in
        # deepgemm-src/csrc/apis/attention.hpp firing when we try to pass
        # the legacy (num_sms // 2 + 1, 2) layout). The base scheduler
        # buffer is the only layout the kernel will accept now. The DSL
        # path uses its own schedule buffer instead (see below).
        scheduler_metadata_buffer = metadata_gen.scheduler_metadata_buffer
    else:
        q_fp8 = q_fp8.view(-1, 1, *q_fp8.shape[2:])
        num_tokens = batch_size * next_n
        # New API requires 2D; each expanded token becomes a (1,) row.
        context_lens = metadata_gen.kv_lens_expanded_cuda[:num_tokens].view(-1, 1)
        block_table = metadata_gen.block_table_expanded[:num_tokens]
        scheduler_metadata_buffer = metadata_gen.scheduler_metadata_buffer_expanded

    if use_dsl:
        # DSL design: kNumNextNAtoms = 1 for any real next_n. Reuse the base
        # `scheduler_metadata_buffer` which is also built with num_atoms=1
        # (from a (num_gen, 1) input shape). 1D contiguous kv_lens slice
        # suffices for context_lens (all next_n positions share the same KV
        # length on this path; kernel signature is 1D).
        dsl_context_lens = metadata_gen.gen_indexer_kv_lens_cuda_runtime
        assert dsl_context_lens is not None
        logits = torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8_pool,
            weights,
            dsl_context_lens,
            block_table,
            metadata_gen.scheduler_metadata_buffer,
            max_model_len,
        )
    else:
        logits = fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8_pool,
            weights,
            context_lens,
            block_table,
            scheduler_metadata_buffer,
            max_model_len,
        )
    print(f"✓ Kernel output shape: {logits.shape}")

    # Reference: Reconstruct BF16 cache from original values
    print("\n=== Reference Computation ===")
    num_blocks = kv_cache_fp8_pool.shape[0]
    kv_cache_bf16 = torch.zeros(
        (num_blocks, block_size, 1, head_dim), device="cuda", dtype=torch.bfloat16
    )

    # Populate cache with variable-length sequences
    context_offset = 0
    gen_offset = 0
    for seq_idx in range(batch_size):
        seq_context_len = num_ctx_kv_tokens[seq_idx].item()
        seq_gen_len = num_gen_kv_tokens[seq_idx].item()

        # Write context tokens
        for token_pos in range(seq_context_len):
            block_idx = token_pos // block_size
            pos_in_block = token_pos % block_size
            physical_block_id = metadata_gen.indexer_k_cache_block_offsets[
                seq_idx, block_idx
            ].item()
            if physical_block_id >= 0:
                kv_cache_bf16[physical_block_id, pos_in_block, 0, :] = k_context_bf16[
                    context_offset + token_pos
                ]

        # Write generation tokens
        for gen_token_idx in range(seq_gen_len):
            token_pos = seq_context_len + gen_token_idx
            block_idx = token_pos // block_size
            pos_in_block = token_pos % block_size
            physical_block_id = metadata_gen.indexer_k_cache_block_offsets[
                seq_idx, block_idx
            ].item()
            if physical_block_id >= 0:
                kv_cache_bf16[physical_block_id, pos_in_block, 0, :] = k_gen_bf16[
                    gen_offset + gen_token_idx
                ]

        context_offset += seq_context_len
        gen_offset += seq_gen_len

    num_tokens_cuda = final_lens.cuda()
    num_kv_tokens_cuda = final_kv_lens.cuda()
    ref_logits = paged_mqa_logits(
        q,
        kv_cache_bf16,
        weights,
        num_tokens_cuda[0:batch_size],
        num_kv_tokens_cuda[0:batch_size],
        metadata_gen.indexer_k_cache_block_offsets,
        max_model_len,
        compress_ratio,
    )
    print(f"✓ Reference output shape: {ref_logits.shape}")

    # Validate: Compare masked outputs (handle variable lengths and next_n)
    print("\n=== Validation ===")

    # Expand context lens for each query: each sequence has next_n queries
    # Query at position i (where i = 0..next_n-1) attends to tokens up to (context_len - next_n + i)
    positions = torch.arange(max_model_len, device="cuda").unsqueeze(0)  # [1, max_model_len]

    # For each query, compute its end position
    # Shape: [batch_size * next_n]
    row_indices = torch.arange(batch_size * next_n, device="cuda") // next_n  # Which sequence
    next_n_offset = (
        torch.arange(batch_size * next_n, device="cuda") % next_n
    )  # Query offset within sequence
    query_end_positions = (
        num_tokens_cuda[row_indices] - next_n + next_n_offset
    )  # [batch_size * next_n]

    # Create mask: positions <= query_end_position
    # Shape: [batch_size * next_n, max_model_len]
    mask = positions < (query_end_positions.unsqueeze(1) + 1) // compress_ratio

    diff = _calc_diff(logits.masked_fill(~mask, 0), ref_logits.masked_fill(~mask, 0))

    assert diff < 1e-3, f"Accuracy check failed: {diff=}"
    print(f"✅ Test passed! Accuracy: {diff:.6f} < 1e-3")
    print(f"   Total cache tokens: {final_lens.sum().item()}, Avg: {final_lens.float().mean():.1f}")


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_blackwell
@pytest.mark.parametrize("batch_size,next_n", [(4, 1), (2, 2), (4, 3), (4, 4)])
@pytest.mark.parametrize(
    "backend",
    [
        "deepgemm",
        pytest.param(
            "dsl",
            marks=pytest.mark.skip(
                reason=(
                    "CuTe DSL FP4 paged decode direct test currently mismatches "
                    "the FP4-simulated reference"
                )
            ),
        ),
    ],
)
def test_indexer_decode_with_paged_kv_cache_fp4(batch_size, next_n, backend, dsa_cache_manager):
    """FP4 indexer paged decode test (DeepGEMM + CuTe DSL backends).

    Mirrors test_indexer_decode_with_paged_kv_cache but exercises the FP4
    indexer cache layout end-to-end:
    - cache_manager built with indexer_k_dtype="fp4"
    - K/Q quantized via torch.ops.trtllm.fused_cat_fp4 (same CUDA op used
      by Indexer._prep_q_or_k in dsa.py)
    - kernel:
      * "deepgemm" -> deep_gemm.fp8_fp4_paged_mqa_logits (direct path; DG
        FP4 supports any next_n natively on SM100 via kNextNAtom=1/2)
      * "dsl"      -> torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits.
        The DSL FP4 kernel only supports next_n ∈ {1, 2, 3} natively, so
        the test caller-side reshapes [B, next_n, ...] -> [B*factor,
        eff_next_n, ...] via `_pick_dsl_expand` when the wave-aware picker
        chooses to split (factor > 1).
    - reference fed FP4-simulated bf16 inputs (dequantize the same FP4
      bytes the kernel sees) so FP4 quantization noise cancels in the
      diff check.
    """
    # The golden reference owns the FP4 quant/dequant family. fused_cat_fp4
    # is byte-for-byte equal to DeepGEMM's per_token_cast_to_fp4(use_ue8m0=True,
    # gran_k=32, use_packed_ue8m0=True) -- asserted by
    # test_cpp_custom_ops.py::test_fused_cat_fp4_matches_deepgemm -- so the
    # reference dequantizer decodes fused_cat_fp4's output directly.
    cast_back_from_fp4 = DSAVanillaIndexer.dequantize_fp4
    from tensorrt_llm._torch.attention.backends.sparse.dsa import _pick_dsl_expand
    from tensorrt_llm.deep_gemm import fp8_fp4_paged_mqa_logits

    use_dsl = backend == "dsl"

    torch.manual_seed(123)
    random.seed(123)

    # DG FP4 kernel requires head_dim=128 and num_heads ∈ {32, 64}.
    heads, head_dim = (64, 128)
    pe_dim = head_dim // 2
    block_size = 64
    avg_context_len = 2048
    num_gen_tokens = next_n
    max_model_len = 4096
    layer_idx = 0

    # Generate variable context lengths per sequence
    context_lens_context = torch.randint(
        int(0.7 * avg_context_len),
        int(1.4 * avg_context_len),
        (batch_size,),
        dtype=torch.int32,
        device="cpu",
    )
    final_lens = context_lens_context + num_gen_tokens

    print("\n=== Test Config (FP4) ===")
    print(f"  Batch: {batch_size}, Next_N: {next_n}, Heads: {heads}, Head_dim: {head_dim}")
    print(f"  Context lengths: {context_lens_context.tolist()}")
    print(f"  Final lengths: {final_lens.tolist()}")

    # Setup: FP4 cache manager + indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        indexer_k_dtype="fp4",
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=final_lens.tolist(), is_gen=False
    )

    total_context_tokens = context_lens_context.sum().item()
    q = torch.randn((batch_size, next_n, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((batch_size * next_n, heads), device="cuda", dtype=torch.float32)
    k_context_bf16 = torch.randn(
        (total_context_tokens, head_dim), device="cuda", dtype=torch.bfloat16
    )
    k_gen_bf16 = torch.randn(
        (batch_size * num_gen_tokens, head_dim), device="cuda", dtype=torch.bfloat16
    )

    def _force_direct_path(meta):
        """Reconfigure mock metadata so Indexer.prepare populates the direct
        path's next_n>1 schedule.

        DG FP4 supports any next_n natively on SM100 via kNextNAtom=1/2.
        But the mock helper derives `use_expanded_buffers_for_mtp` from
        the OLD FP8 limits and aliases `scheduler_metadata_buffer_full_next_n`
        to the base buffer when expand mode is on — both of which would
        leave the direct-path schedule unpopulated. Override:
          - use_expanded_buffers_for_mtp = False (so the next_n=1 +
            _full_next_n populate path in Indexer.prepare fires)
          - re-allocate _full_next_n as a separate tensor (so the second
            populate doesn't clobber the first)
        """
        meta.use_expanded_buffers_for_mtp = False
        meta.scheduler_metadata_buffer_full_next_n = torch.zeros(
            (meta.num_sms + 1, 2), device="cuda", dtype=torch.int32
        )

    def _force_dsl_expand_setup(meta):
        """Mirror DSAtrtllmAttentionMetadata.prepare's `expand_for_dsl`
        populate so Indexer.prepare can build the schedule from
        kv_lens_expanded_cuda. Calls the wave-aware picker; expand only
        happens when factor > 1.

        Always sets `expand_for_dsl=True` (analogous to dsa.py's prepare)
        and writes the picker decision to `dsl_expand_factor`/`dsl_atom` so
        downstream Indexer.prepare + forward read the same values.
        """
        if meta.num_generations == 0:
            return
        meta.expand_for_dsl = True
        next_n = 1 + meta.max_draft_tokens
        # FP4 kernel supports atoms ∈ {1, 2, 3}; matches dsa.py's
        # `kernel_atoms = (1, 2, 3) if use_fp4 else (1, 2, 3, 4)` path.
        gen_kv_lens = meta.kv_lens[meta.num_contexts : meta.num_seqs]
        max_ctx = int(gen_kv_lens.max().item()) if gen_kv_lens.numel() else 0
        factor, atom = _pick_dsl_expand(
            next_n,
            batch_size=meta.num_generations,
            max_ctx=max_ctx,
            num_sms=meta.num_sms,
            kernel_atoms=(1, 2, 3),
        )
        meta.dsl_expand_factor = factor
        meta.dsl_atom = atom
        if factor <= 1:
            # Picker chose kernel-native; no buffer populate needed.
            return
        num_tokens = meta.num_generations * factor
        gen_kv_lens_expanded = gen_kv_lens.repeat_interleave(factor)
        meta.kv_lens_expanded_host[:num_tokens].copy_(gen_kv_lens_expanded)
        meta.kv_lens_expanded_cuda[:num_tokens].copy_(
            meta.kv_lens_expanded_host[:num_tokens], non_blocking=True
        )
        # block_table: repeat each row `factor` times.
        max_len = meta.host_indexer_k_cache_block_offsets.shape[1]
        gen_block_tensor = meta.host_indexer_k_cache_block_offsets[
            meta.num_contexts : meta.num_seqs, :max_len
        ]
        expanded_blocks = gen_block_tensor.repeat_interleave(factor, dim=0)
        meta.host_block_table_expanded[:num_tokens, :max_len].copy_(
            expanded_blocks, non_blocking=True
        )
        meta.block_table_expanded[:num_tokens].copy_(
            meta.host_block_table_expanded[:num_tokens], non_blocking=True
        )
        meta.block_table_expanded.clamp_(min=0)

    # ---- Phase 1: write context tokens as FP4 ----
    print(f"\n=== Phase 1: Context (variable tokens/seq) ({backend}) ===")
    metadata_context = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=context_lens_context.clone(),
        kv_lens=context_lens_context.clone(),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_context_tokens,
        num_tokens=total_context_tokens,
        max_draft_tokens=next_n - 1,
        use_cute_dsl_paged_mqa_logits=use_dsl,
    )
    if not use_dsl:
        _force_direct_path(metadata_context)
    Indexer.prepare(metadata_context)

    # Real path: split K at head_dim//2 + fused_cat_fp4 (mirrors
    # Indexer._prep_q_or_k at dsa.py:2046-2050).
    k_context_fp4, k_context_scale = torch.ops.trtllm.fused_cat_fp4(
        k_context_bf16[:, :pe_dim].contiguous(),
        k_context_bf16[:, pe_dim:].contiguous(),
    )
    indexer._update_k_cache(k_context_fp4, k_context_scale, metadata_context)
    print(f"✓ Wrote {total_context_tokens} FP4 context tokens to cache")

    # ---- Phase 2: write generation tokens as FP4 ----
    print(f"\n=== Phase 2: Generation ({num_gen_tokens} tokens/seq) ===")
    metadata_gen = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=0,
        num_generations=batch_size,
        seq_lens=torch.tensor([num_gen_tokens] * batch_size, dtype=torch.int32, device="cpu"),
        kv_lens=final_lens.clone(),
        num_cached_tokens=context_lens_context.tolist(),
        cache_manager=cache_manager,
        num_ctx_tokens=0,
        num_tokens=batch_size * num_gen_tokens,
        max_draft_tokens=next_n - 1,
        use_cute_dsl_paged_mqa_logits=use_dsl,
    )
    if not use_dsl:
        _force_direct_path(metadata_gen)
    else:
        # Unconditional for DSL: picker inside decides factor (1 = native,
        # >1 = atom-split). Mirrors dsa.py's `if expand_for_dsl and
        # num_generations > 0` block which runs for any next_n ≥ 2.
        _force_dsl_expand_setup(metadata_gen)
    Indexer.prepare(metadata_gen)

    k_gen_fp4, k_gen_scale = torch.ops.trtllm.fused_cat_fp4(
        k_gen_bf16[:, :pe_dim].contiguous(),
        k_gen_bf16[:, pe_dim:].contiguous(),
    )
    indexer._update_k_cache(k_gen_fp4, k_gen_scale, metadata_gen)
    print(f"✓ Wrote {batch_size * num_gen_tokens} FP4 generation tokens to cache")

    # ---- Quantize Q to FP4 ----
    q_flat = q.view(-1, head_dim)
    q_fp4_flat, q_scale_flat = torch.ops.trtllm.fused_cat_fp4(
        q_flat[:, :pe_dim].contiguous(),
        q_flat[:, pe_dim:].contiguous(),
    )
    # DG fp8_fp4_paged_mqa_logits expects (q_fp4: int8 [B,next_n,H,D//2],
    # sf_q: int32 [B,next_n,H]).
    q_fp4 = q_fp4_flat.view(batch_size, next_n, heads, pe_dim)
    sf_q = q_scale_flat.view(batch_size, next_n, heads)

    # ---- Kernel call ----
    print(f"\n=== Kernel Execution ({backend.upper()} FP4) ===")
    kv_cache_fp4_pool = cache_manager.get_indexer_k_cache_buffers(layer_idx)

    if use_dsl:
        # DSL FP4 path: q tuple split into two args, q.dtype == uint8.
        # The picker decision (factor, atom) was cached on metadata_gen
        # in `_force_dsl_expand_setup`; expand only when factor > 1.
        # The wiring under test is dsa.py's sparse_attn_indexer DSL FP4 branch.
        dsl_q = q_fp4.view(torch.uint8)
        dsl_sf_q = sf_q
        dsl_context_lens = metadata_gen.kv_lens_cuda_runtime[0:batch_size]
        dsl_block_table = metadata_gen.indexer_k_cache_block_offsets[0:batch_size]
        dsl_schedule_meta = metadata_gen.scheduler_metadata_buffer

        if metadata_gen.dsl_expand_factor > 1:
            factor = metadata_gen.dsl_expand_factor
            eff_next_n = metadata_gen.dsl_atom
            exp_B = batch_size * factor
            dsl_q = dsl_q.reshape(exp_B, eff_next_n, heads, pe_dim)
            dsl_sf_q = dsl_sf_q.reshape(exp_B, eff_next_n, heads)
            dsl_context_lens = metadata_gen.kv_lens_expanded_cuda[:exp_B]
            dsl_block_table = metadata_gen.block_table_expanded[:exp_B]
            dsl_schedule_meta = metadata_gen.scheduler_metadata_buffer_expanded

        logits = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
            dsl_q,
            dsl_sf_q,
            kv_cache_fp4_pool,
            weights,
            dsl_context_lens,
            dsl_block_table,
            dsl_schedule_meta,
            max_model_len,
        )
    else:
        # DG FP4 direct path: DG supports any next_n natively on SM100 via
        # kNextNAtom=(kNextN % 2 == 0) ? 2 : 1, so we always pass the
        # original (B, next_n, ...) shape (no expand). dsa.py's
        # use_expanded_buffers_for_mtp gate (lines 962-966) inherits FP8's
        # next_n limit and is overly conservative for FP4; fixing it is
        # out of scope here.
        context_lens_2d = metadata_gen.kv_lens_cuda_2d[0:batch_size, 0:next_n]
        block_table_kernel = metadata_gen.indexer_k_cache_block_offsets[0:batch_size]
        # Schedule buffer: next_n=1 uses the base buffer (built from
        # (num_gen, 1)); next_n>1 uses the _full_next_n variant (built from
        # (num_gen, next_n) so num_next_n_atoms encodes the real next_n).
        if next_n == 1:
            scheduler_metadata = metadata_gen.scheduler_metadata_buffer
        else:
            scheduler_metadata = metadata_gen.scheduler_metadata_buffer_full_next_n

        logits = fp8_fp4_paged_mqa_logits(
            (q_fp4, sf_q),
            kv_cache_fp4_pool,
            weights,
            context_lens_2d,
            block_table_kernel,
            scheduler_metadata,
            max_model_len,
            logits_dtype=torch.float32,
        )
    print(f"✓ Kernel output shape: {logits.shape}")

    # ---- Reference: dequantize FP4 → simulated bf16 → fp32 matmul ----
    print("\n=== Reference Computation (FP4-simulated) ===")
    # FP4 packs UE8M0 with gran_k=32 (4 scales per token at head_dim=128);
    # fused_cat_fp4 packs those 4 UE8M0 exponents into 1 int32 (use_packed_ue8m0=True).
    q_simulated = cast_back_from_fp4(
        q_fp4_flat,
        q_scale_flat,
        gran_k=32,
        use_packed_ue8m0=True,
    ).view(batch_size, next_n, heads, head_dim)
    k_context_sim = cast_back_from_fp4(
        k_context_fp4,
        k_context_scale,
        gran_k=32,
        use_packed_ue8m0=True,
    )
    k_gen_sim = cast_back_from_fp4(
        k_gen_fp4,
        k_gen_scale,
        gran_k=32,
        use_packed_ue8m0=True,
    )

    # Reconstruct simulated KV cache in [num_blocks, block_size, 1, head_dim].
    # Use fp32 directly so the ref matmul stays in fp32; bf16 matmul noise
    # would dominate the FP4 quantization noise we're trying to cancel.
    num_blocks = kv_cache_fp4_pool.shape[0]
    kv_cache_sim = torch.zeros(
        (num_blocks, block_size, 1, head_dim), device="cuda", dtype=torch.float32
    )
    context_offset = 0
    gen_offset = 0
    for seq_idx in range(batch_size):
        seq_context_len = context_lens_context[seq_idx].item()
        for token_pos in range(seq_context_len):
            block_idx = token_pos // block_size
            pos_in_block = token_pos % block_size
            physical_block_id = metadata_gen.indexer_k_cache_block_offsets[
                seq_idx, block_idx
            ].item()
            if physical_block_id >= 0:
                kv_cache_sim[physical_block_id, pos_in_block, 0, :] = k_context_sim[
                    context_offset + token_pos
                ]
        for gen_token_idx in range(num_gen_tokens):
            token_pos = seq_context_len + gen_token_idx
            block_idx = token_pos // block_size
            pos_in_block = token_pos % block_size
            physical_block_id = metadata_gen.indexer_k_cache_block_offsets[
                seq_idx, block_idx
            ].item()
            if physical_block_id >= 0:
                kv_cache_sim[physical_block_id, pos_in_block, 0, :] = k_gen_sim[
                    gen_offset + gen_token_idx
                ]
        context_offset += seq_context_len
        gen_offset += num_gen_tokens

    num_tokens_cuda = final_lens.cuda()
    num_kv_tokens_cuda = final_lens.cuda()
    ref_logits = paged_mqa_logits(
        q_simulated.float(),
        kv_cache_sim,
        weights,
        num_tokens_cuda[0:batch_size],
        num_kv_tokens_cuda[0:batch_size],
        metadata_gen.indexer_k_cache_block_offsets,
        max_model_len,
    )
    print(f"✓ Reference output shape: {ref_logits.shape}")

    # ---- Validation ----
    print("\n=== Validation ===")
    context_lens_cuda = metadata_gen.kv_lens_cuda_runtime
    positions = torch.arange(max_model_len, device="cuda").unsqueeze(0)
    row_indices = torch.arange(batch_size * next_n, device="cuda") // next_n
    next_n_offset = torch.arange(batch_size * next_n, device="cuda") % next_n
    query_end_positions = context_lens_cuda[row_indices] - next_n + next_n_offset
    mask = positions <= query_end_positions.unsqueeze(1)

    diff = _calc_diff(
        logits.float().masked_fill(~mask, 0),
        ref_logits.float().masked_fill(~mask, 0),
    )
    # FP4 quantization noise dominates; kernel-layer FP4 test uses 0.02
    # cosine-style diff (test_cute_dsl_fp4_paged_mqa_logits.py:493).
    # Match that threshold here.
    assert diff < 0.02, f"FP4 accuracy check failed ({backend}): diff={diff:.6f}"
    print(f"✅ FP4 Test passed ({backend})! diff={diff:.6f} < 0.02")
    print(f"   Total cache tokens: {final_lens.sum().item()}, Avg: {final_lens.float().mean():.1f}")


def test_compute_cu_seqlen_bounds_nocache():
    """Simple test case with 2 sequences."""
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    num_contexts = 2
    num_ctx_tokens = 7

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, None
    )

    # Expected results:
    # Seq 0: tokens [0,1,2], KV [0,1,2]
    #   Token 0: [0, 1)
    #   Token 1: [0, 2)
    #   Token 2: [0, 3)
    # Seq 1: tokens [3,4,5,6], KV [3,4,5,6]
    #   Token 3: [3, 4)
    #   Token 4: [3, 5)
    #   Token 5: [3, 6)
    #   Token 6: [3, 7)

    expected_ks = torch.tensor([0, 0, 0, 3, 3, 3, 3], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"cu_seqlen_ks mismatch:\nGot:      {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"cu_seqlen_ke mismatch:\nGot:      {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )


def test_compute_cu_seqlen_bounds_with_cache():
    """
    Test case with 2 sequences using chunked prefill (with cached tokens).

    Scenario:
    - Seq 0: 2 cached tokens, 3 new tokens being added
    - Seq 1: 1 cached token, 4 new tokens being added
    """
    # New tokens being added in this chunk
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device="cuda")

    # Previously cached tokens
    cached_token_lens = torch.tensor([2, 1], dtype=torch.int32, device="cuda")

    num_contexts = 2
    num_ctx_tokens = 7  # 3 + 4 new tokens total

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
    )

    # Expected results:
    #
    # Seq 0: KV has [cached: 0,1] + [new: 2,3,4] = total 5 KV tokens, global range [0:5]
    #   New Q token 0 (local pos 0): attends to cached(2) + self(1) = [0, 3)
    #   New Q token 1 (local pos 1): attends to cached(2) + 0,1(2) = [0, 4)
    #   New Q token 2 (local pos 2): attends to cached(2) + 0,1,2(3) = [0, 5)
    #
    # Seq 1: KV has [cached: 0] + [new: 1,2,3,4] = total 5 KV tokens, global range [5:10]
    #   New Q token 0 (local pos 0, global Q pos 3): attends to cached(1) + self(1) = [5, 7)
    #   New Q token 1 (local pos 1, global Q pos 4): attends to cached(1) + 0,1(2) = [5, 8)
    #   New Q token 2 (local pos 2, global Q pos 5): attends to cached(1) + 0,1,2(3) = [5, 9)
    #   New Q token 3 (local pos 3, global Q pos 6): attends to cached(1) + 0,1,2,3(4) = [5, 10)

    expected_ks = torch.tensor([0, 0, 0, 5, 5, 5, 5], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([3, 4, 5, 7, 8, 9, 10], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"cu_seqlen_ks mismatch:\nGot:      {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"cu_seqlen_ke mismatch:\nGot:      {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )


def test_compute_cu_seqlen_bounds_with_cache_edge_cases():
    """Additional edge case tests for chunked prefill with cache."""

    # Case 1: No cached tokens (should behave similarly to nocache version but with global KV offsets)
    seq_lens = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    cached_token_lens = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    num_contexts = 2
    num_ctx_tokens = 5

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
    )

    # Seq 0: KV [0:2], Q tokens attend to [0,1), [0,2)
    # Seq 1: KV [2:5], Q tokens attend to [2,3), [2,4), [2,5)
    expected_ks = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"Case 1 - cu_seqlen_ks mismatch:\nGot: {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"Case 1 - cu_seqlen_ke mismatch:\nGot: {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )

    # Case 2: Single new token per sequence
    seq_lens = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    cached_token_lens = torch.tensor([5, 3], dtype=torch.int32, device="cuda")
    num_contexts = 2
    num_ctx_tokens = 2

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
    )

    # Seq 0: 5 cached + 1 new = 6 total KV, global [0:6]
    #   New Q token 0: attends to cached(5) + self(1) = [0, 6)
    # Seq 1: 3 cached + 1 new = 4 total KV, global [6:10]
    #   New Q token 0: attends to cached(3) + self(1) = [6, 10)
    expected_ks = torch.tensor([0, 6], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([6, 10], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"Case 2 - cu_seqlen_ks mismatch:\nGot: {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"Case 2 - cu_seqlen_ke mismatch:\nGot: {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )

    # Case 3: Different cached amounts across sequences
    seq_lens = torch.tensor([2, 1, 3], dtype=torch.int32, device="cuda")
    cached_token_lens = torch.tensor([10, 0, 5], dtype=torch.int32, device="cuda")
    num_contexts = 3
    num_ctx_tokens = 6

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
    )

    # Seq 0: 10 cached + 2 new = 12 total KV, global [0:12]
    #   Q token 0 (local 0): cached(10) + self(1) = [0, 11)
    #   Q token 1 (local 1): cached(10) + 0,1(2) = [0, 12)
    # Seq 1: 0 cached + 1 new = 1 total KV, global [12:13]
    #   Q token 0 (local 0): cached(0) + self(1) = [12, 13)
    # Seq 2: 5 cached + 3 new = 8 total KV, global [13:21]
    #   Q token 0 (local 0): cached(5) + self(1) = [13, 19)
    #   Q token 1 (local 1): cached(5) + 0,1(2) = [13, 20)
    #   Q token 2 (local 2): cached(5) + 0,1,2(3) = [13, 21)
    expected_ks = torch.tensor([0, 0, 12, 13, 13, 13], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([11, 12, 13, 19, 20, 21], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"Case 3 - cu_seqlen_ks mismatch:\nGot: {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"Case 3 - cu_seqlen_ke mismatch:\nGot: {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )

    # Case 4: All tokens cached, single new token
    seq_lens = torch.tensor([1], dtype=torch.int32, device="cuda")
    cached_token_lens = torch.tensor([100], dtype=torch.int32, device="cuda")
    num_contexts = 1
    num_ctx_tokens = 1

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
    )

    # Seq 0: 100 cached + 1 new = 101 total KV
    #   Q token 0: attends to all = [0, 101)
    expected_ks = torch.tensor([0], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([101], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"Case 4 - cu_seqlen_ks mismatch:\nGot: {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"Case 4 - cu_seqlen_ke mismatch:\nGot: {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )


def test_compute_cu_seqlen_bounds_with_cache_properties():
    """Property-based tests to verify invariants of the with_cache function."""

    for trial in range(10):
        num_contexts = random.randint(1, 5)
        seq_lens = torch.randint(1, 10, (num_contexts,), dtype=torch.int32, device="cuda")
        cached_token_lens = torch.randint(0, 20, (num_contexts,), dtype=torch.int32, device="cuda")
        num_ctx_tokens = seq_lens.sum().item()

        cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
            seq_lens, num_contexts, num_ctx_tokens, cached_token_lens
        )

        # Property 1: Output length matches num_ctx_tokens
        assert cu_seqlen_ks.shape[0] == num_ctx_tokens, (
            f"Trial {trial}: ks length mismatch: {cu_seqlen_ks.shape[0]} != {num_ctx_tokens}"
        )
        assert cu_seqlen_ke.shape[0] == num_ctx_tokens, (
            f"Trial {trial}: ke length mismatch: {cu_seqlen_ke.shape[0]} != {num_ctx_tokens}"
        )

        # Property 2: End > Start for all tokens
        assert torch.all(cu_seqlen_ke > cu_seqlen_ks), (
            f"Trial {trial}: End indices must be greater than start indices"
        )

        # Property 3: End indices are strictly increasing within each sequence
        offset = 0
        for seq_idx in range(num_contexts):
            seq_len = seq_lens[seq_idx].item()
            seq_ke = cu_seqlen_ke[offset : offset + seq_len]

            # Each token should attend to one more KV position than previous
            if seq_len > 1:
                diffs = seq_ke[1:] - seq_ke[:-1]
                assert torch.all(diffs == 1), (
                    f"Trial {trial}: Seq {seq_idx} - consecutive ke diffs should be 1, got {diffs.tolist()}"
                )

            offset += seq_len

        # Property 4: First token in each sequence has correct attention window size
        offset = 0
        for seq_idx in range(num_contexts):
            seq_len = seq_lens[seq_idx].item()
            cached_len = cached_token_lens[seq_idx].item()

            # First new Q token should attend to all cached + itself
            expected_window_size = cached_len + 1
            actual_window_size = (cu_seqlen_ke[offset] - cu_seqlen_ks[offset]).item()

            assert actual_window_size == expected_window_size, (
                f"Trial {trial}: Seq {seq_idx} first token: "
                f"expected window {expected_window_size}, got {actual_window_size}"
            )

            offset += seq_len

        # Property 5: KV sequences are non-overlapping and contiguous in global space
        kv_lens = cached_token_lens + seq_lens
        expected_total_kv = kv_lens.sum().item()

        # Last token of last sequence should end at total KV count
        assert cu_seqlen_ke[-1].item() == expected_total_kv, (
            f"Trial {trial}: Last ke should equal total KV count: {cu_seqlen_ke[-1].item()} != {expected_total_kv}"
        )


def test_compute_cu_seqlen_bounds_nocache_compressed_kv():
    """Simple test case with 2 sequences and compressed KV."""
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    num_contexts = 2
    num_ctx_tokens = 7
    compress_ratio = 2

    kv_lens = seq_lens // compress_ratio

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, None, kv_lens, compress_ratio
    )

    # Expected results:
    # Seq 0: tokens [0,1,2], KV [0]
    #   Token 0: [0, 0)
    #   Token 1: [0, 1)
    #   Token 2: [0, 1)
    # Seq 1: tokens [3,4,5,6], KV [1,2]
    #   Token 3: [1, 1)
    #   Token 4: [1, 2)
    #   Token 5: [1, 2)
    #   Token 6: [1, 3)

    expected_ks = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([0, 1, 1, 1, 2, 2, 3], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"cu_seqlen_ks mismatch:\nGot:      {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"cu_seqlen_ke mismatch:\nGot:      {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )


def test_compute_cu_seqlen_bounds_with_cache_compressed_kv():
    """
    Test case with 2 sequences using chunked prefill (with cached tokens) and compressed KV.

    Scenario:
    - Seq 0: 2 cached tokens, 3 new tokens being added
    - Seq 1: 1 cached token, 4 new tokens being added
    """
    compress_ratio = 2
    # New tokens being added in this chunk
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    # Previously cached tokens
    num_past_tokens = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    kv_lens = (num_past_tokens + seq_lens) // compress_ratio

    num_contexts = 2
    num_ctx_tokens = 7  # 3 + 4 new tokens total

    cu_seqlen_ks, cu_seqlen_ke = compute_cu_seqlen_kv_bounds_with_cache(
        seq_lens, num_contexts, num_ctx_tokens, num_past_tokens, kv_lens, compress_ratio
    )

    # Expected results:
    #
    # Seq 0: req has [past: 0,1] + [new: 2,3,4] = total 5 tokens, compressed to 2 KV tokens, global range [0:2]
    #   New Q token 0: [0, 1)
    #   New Q token 1: [0, 2)
    #   New Q token 2: [0, 2]
    #
    # Seq 1: req has [past: 0] + [new: 1,2,3,4] = total 5 tokens, compressed to 2 KV tokens, global range [2:4]
    #   New Q token 0: [2, 3)
    #   New Q token 1: [2, 3)
    #   New Q token 2: [2, 4)
    #   New Q token 3: [2, 4)

    expected_ks = torch.tensor([0, 0, 0, 2, 2, 2, 2], dtype=torch.int32, device="cuda")
    expected_ke = torch.tensor([1, 2, 2, 3, 3, 4, 4], dtype=torch.int32, device="cuda")

    assert torch.equal(cu_seqlen_ks, expected_ks), (
        f"cu_seqlen_ks mismatch:\nGot:      {cu_seqlen_ks.tolist()}\nExpected: {expected_ks.tolist()}"
    )
    assert torch.equal(cu_seqlen_ke, expected_ke), (
        f"cu_seqlen_ke mismatch:\nGot:      {cu_seqlen_ke.tolist()}\nExpected: {expected_ke.tolist()}"
    )


@pytest.mark.parametrize(
    "max_chunk_size,seq_lens,start_idx,expected_specs",
    [
        # Small requests - single chunk
        (1000, [200, 300, 400], 0, [[(0, 0, 200, 0), (1, 0, 300, 200), (2, 0, 400, 500)]]),
        # Small requests - multiple chunks
        (
            1000,
            [400, 500, 300, 600],
            0,
            [[(0, 0, 400, 0), (1, 0, 500, 400)], [(2, 0, 300, 900), (3, 0, 600, 1200)]],
        ),
        # Large request - intra-request chunking
        (1000, [2500], 0, [[(0, 0, 1000, 0)], [(0, 1000, 2000, 0)], [(0, 2000, 2500, 0)]]),
        # Mixed: small + large + small
        (
            1000,
            [400, 2500, 300],
            0,
            [
                [(0, 0, 400, 0)],
                [(1, 0, 1000, 400)],
                [(1, 1000, 2000, 400)],
                [(1, 2000, 2500, 400)],
                [(2, 0, 300, 2900)],
            ],
        ),
        # Edge case: exact chunk size
        (1000, [1000], 0, [[(0, 0, 1000, 0)]]),
        # Edge case: non-zero start index
        (1000, [100, 200, 300], 1, [[(1, 0, 200, 100), (2, 0, 300, 300)]]),
    ],
    ids=["small_single", "small_multi", "large_chunked", "mixed", "exact_size", "non_zero_start"],
)
@pytest.mark.cpu_only
def test_split_prefill_chunks(max_chunk_size, seq_lens, start_idx, expected_specs):
    """
    Test split_prefill_chunks covering:
    - Request-level chunking (small requests)
    - Intra-request Q-block chunking (large requests)
    - Mixed scenarios
    - Edge cases
    """
    seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int32)
    chunk_groups = split_prefill_chunks(seq_lens_tensor, max_chunk_size, start_idx=start_idx)

    assert len(chunk_groups) == len(expected_specs), (
        f"Expected {len(expected_specs)} chunks, got {len(chunk_groups)}"
    )

    for i, expected in enumerate(expected_specs):
        assert chunk_groups[i] == expected, (
            f"Chunk {i} mismatch:\nGot:      {chunk_groups[i]}\nExpected: {expected}"
        )

    print("✅ test_split_prefill_chunks passed")


@pytest.mark.parametrize(
    "q_lens,kv_lens,elem_budget,expected_groups",
    [
        # Short prompts with no cached KV stay packed.
        ([100, 200, 300], [25, 50, 75], 1 << 26, [[0, 1, 2]]),
        # Prefix-reuse hits: few new tokens, long compressed context each.
        # Two fit (1000 x 32000), three do not (1500 x 48000).
        ([500, 500, 500, 500], [16000] * 4, 1 << 26, [[0, 1], [2, 3]]),
        # A request over budget by itself gets its own group, and does not
        # absorb the small request that follows it.
        ([8192, 16], [262144, 4], 1 << 26, [[0], [1]]),
        # A zero budget isolates every request.
        ([1, 1, 1], [1, 1, 1], 0, [[0], [1], [2]]),
        ([], [], 1 << 26, []),
    ],
    ids=["short_packed", "reuse_hits_split", "oversized_alone", "zero_budget", "empty"],
)
@pytest.mark.cpu_only
def test_group_prefill_requests_by_logits_budget(q_lens, kv_lens, elem_budget, expected_groups):
    groups = group_prefill_requests_by_logits_budget(q_lens, kv_lens, elem_budget)
    assert groups == expected_groups
    for group in groups:
        if len(group) > 1:
            packed = sum(q_lens[i] for i in group) * sum(kv_lens[i] for i in group)
            assert packed <= elem_budget


@pytest.mark.parametrize(
    "q_lens,kv_lens,elem_budget,q_range,expected_chunks",
    [
        # Without a range, whole requests are grouped by the budget.
        (
            [500, 500, 500, 500],
            [16000] * 4,
            1 << 26,
            (0, None),
            [[(0, 0, 500, 0), (1, 0, 500, 500)], [(2, 0, 500, 1000), (3, 0, 500, 1500)]],
        ),
        # Requests cut by the range keep only their covered tokens, alone.
        (
            [100, 300, 100],
            [10, 10, 10],
            1 << 26,
            (50, 450),
            [[(0, 50, 100, 0)], [(1, 0, 300, 100)], [(2, 0, 50, 400)]],
        ),
        # Whole requests between two cut ones are still grouped together.
        (
            [100, 20, 30, 100],
            [10, 10, 10, 10],
            1 << 26,
            (50, 200),
            [[(0, 50, 100, 0)], [(1, 0, 20, 100), (2, 0, 30, 120)], [(3, 0, 50, 150)]],
        ),
        # A range inside one request covers a middle piece of it.
        ([1000], [1000], 1 << 26, (250, 500), [[(0, 250, 500, 0)]]),
        ([100], [100], 1 << 26, (100, 100), []),
    ],
    ids=["full_range", "cut_edges", "group_between_cuts", "middle_piece", "empty_range"],
)
@pytest.mark.cpu_only
def test_plan_mla_chunked_prefill_chunks(q_lens, kv_lens, elem_budget, q_range, expected_chunks):
    q_begin, q_end = q_range
    chunks = plan_mla_chunked_prefill_chunks(q_lens, kv_lens, elem_budget, q_begin, q_end)
    assert chunks == expected_chunks


@pytest.mark.parametrize(
    "packed_budget,mqa_budget,max_num_tokens,max_seq_len,expected",
    [
        # Long-context configs keep the packed cap.
        (1 << 28, 1 << 31, 8192, 1 << 20, 1 << 28),
        # A short max_seq_len bounds every single-request tile below the cap.
        (1 << 28, 1 << 31, 8192, 4096, 8192 * 4096),
        # So does a lowered per-call logits budget.
        (1 << 28, 1 << 24, 8192, 1 << 20, 1 << 24),
    ],
    ids=["packed_cap", "max_seq_len_clamp", "mqa_budget_clamp"],
)
@pytest.mark.cpu_only
def test_packed_logits_elem_budget_clamp(
    monkeypatch, packed_budget, mqa_budget, max_num_tokens, max_seq_len, expected
):
    monkeypatch.setattr(dsa_indexer, "_INDEXER_PACKED_LOGITS_ELEM_BUDGET", packed_budget)
    monkeypatch.setattr(dsa_indexer, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", mqa_budget)
    metadata = SimpleNamespace(
        max_num_tokens=max_num_tokens,
        kv_cache_manager=SimpleNamespace(max_seq_len=max_seq_len),
    )
    assert dsa_indexer._packed_logits_elem_budget(metadata) == expected


@pytest.mark.parametrize("tp_size", [2, 3, 4, 8])
@pytest.mark.cpu_only
def test_plan_mla_chunked_prefill_chunks_covers_tp_shares(tp_size):
    rng = random.Random(tp_size)
    q_lens = [rng.randint(1, 3000) for _ in range(23)]
    kv_lens = [q + rng.randint(0, 40000) for q in q_lens]
    elem_budget = 1 << 26
    total = sum(q_lens)
    q_starts = [sum(q_lens[:i]) for i in range(len(q_lens))]
    covered = []
    for rank in range(tp_size):
        q_begin, q_end = total * rank // tp_size, total * (rank + 1) // tp_size
        for chunk in plan_mla_chunked_prefill_chunks(q_lens, kv_lens, elem_budget, q_begin, q_end):
            if len(chunk) > 1:
                assert all(start == 0 and end == q_lens[i] for i, start, end, _ in chunk)
                packed = sum(q_lens[i] for i, *_ in chunk) * sum(kv_lens[i] for i, *_ in chunk)
                assert packed <= elem_budget
            for req_idx, start, end, req_start in chunk:
                assert req_start == q_starts[req_idx]
                covered.append((req_start + start, req_start + end))
    # Every context query token is covered exactly once, in order.
    assert covered[0][0] == 0 and covered[-1][1] == total
    assert all(prev[1] == cur[0] for prev, cur in zip(covered, covered[1:]))


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize(
    "chunk_size,seq_lens_list,chunking_type",
    [
        # Request-level chunking: small requests that fit individually but need chunking as batch
        (512, None, "request_level"),  # Random seq lens, 5 requests
        (1024, None, "request_level"),  # Random seq lens, 4 requests
        (2048, None, "request_level"),  # Random seq lens, 4 requests
        # Two-level chunking: intra-request Q-block splitting for large requests
        (1024, [512, 2500, 800], "two_level"),  # Middle request needs Q-blocks
        (1500, [3200, 1200], "two_level"),  # First request needs 3 Q-blocks
        (1000, [400, 600, 2200, 500], "two_level"),  # Mixed: request 2 needs Q-blocks
    ],
)
def test_indexer_chunked_prefill(
    chunk_size,
    seq_lens_list,
    chunking_type,
    compress_ratio,
    dsa_cache_manager,
):
    """
    Tests for indexer chunked prefill:
    1. Request-level chunking: Multiple small requests packed together
    2. Two-level chunking: Large requests split into Q-blocks + request-level chunking

    Validates that chunked and non-chunked (single-pass) execution produce identical topk indices.
    Tests:
    - Chunk metadata creation and usage
    - K-cache gathering for chunks
    - Variable-length sequence handling
    - Q-block splitting for large requests
    - Correct attention scope per Q-block
    """
    torch.manual_seed(42)
    random.seed(42)

    # Test parameters
    heads, head_dim = 32, 128
    block_size = 64
    index_topk = 2048
    max_model_len = 16384
    layer_idx = 0

    # Generate sequence lengths based on chunking type
    if chunking_type == "request_level":
        # Generate variable seq lens for request-level chunking
        # Each request fits in chunk, but batch exceeds chunk_size
        batch_size = 5 if chunk_size == 512 else 4
        seq_lens_list = []
        for _ in range(batch_size):
            seq_len = random.randint(int(0.3 * chunk_size), int(0.9 * chunk_size))
            seq_lens_list.append(seq_len)
    else:
        # Two-level chunking: use provided seq_lens with large requests
        batch_size = len(seq_lens_list)

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cpu")
    total_tokens = seq_lens.sum().item()
    max_seq_len = seq_lens.max().item()

    # Compute compressed KV token counts
    kv_lens_compressed = seq_lens // compress_ratio
    total_kv_tokens = kv_lens_compressed.sum().item()

    print(f"\n=== Test Config: {chunking_type}, compress_ratio={compress_ratio} ===")
    print(f"  Batch: {batch_size}, Chunk size: {chunk_size}")
    print(f"  Sequence lengths: {seq_lens_list}")
    print(
        f"  Total tokens: {total_tokens}, Total KV tokens: {total_kv_tokens}, Max seq len: {max_seq_len}"
    )

    # Identify large requests for two-level chunking
    if chunking_type == "two_level":
        large_requests = [
            (i, seq_len) for i, seq_len in enumerate(seq_lens_list) if seq_len > chunk_size
        ]
        if large_requests:
            print("  Large requests (Q-block splitting):")
            for req_idx, seq_len in large_requests:
                num_q_blocks = (seq_len + chunk_size - 1) // chunk_size
                print(f"    Request {req_idx}: {seq_len} tokens → {num_q_blocks} Q-blocks")

    # Create cache manager and indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    # Allocate blocks for all sequences
    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=seq_lens_list, is_gen=False
    )

    # Generate test data
    q = torch.randn((total_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((total_kv_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((total_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((total_tokens, 4096), device="cuda", dtype=torch.bfloat16)

    # Quantize inputs
    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)

    # ========== Test Path 1: Chunked Prefill ==========
    print("\n=== Chunked Path ===")

    metadata_chunked = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=seq_lens.clone(),
        kv_lens=seq_lens.clone(),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_tokens,
        num_tokens=total_tokens,
        indexer_max_chunk_size=chunk_size,
        indexer_head_dim=head_dim,
        compress_ratio=compress_ratio,
    )

    Indexer.prepare(metadata_chunked)

    assert metadata_chunked.indexer_prefill_chunks is not None
    num_chunks = len(metadata_chunked.indexer_prefill_chunks)
    print(f"✓ Created {num_chunks} chunks")

    # Print chunk details
    for i, chunk in enumerate(metadata_chunked.indexer_prefill_chunks):
        num_q = chunk.token_end - chunk.token_start
        num_k = chunk.k_token_end - chunk.k_token_start
        print(
            f"  Chunk {i}: Q[{chunk.token_start}:{chunk.token_end}] ({num_q} tokens), "
            f"K[{chunk.k_token_start}:{chunk.k_token_end}] ({num_k} tokens)"
        )

    indexer._update_k_cache(k_fp8, k_scale, metadata_chunked)
    topk_indices_chunked = indexer.sparse_attn_indexer(
        metadata_chunked, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    print(f"✓ Chunked execution completed, shape: {topk_indices_chunked.shape}")

    # ========== Test Path 2: Non-chunked Baseline ==========
    print("\n=== Non-chunked Baseline ===")

    metadata_baseline = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=seq_lens.clone(),
        kv_lens=seq_lens.clone(),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_tokens,
        num_tokens=total_tokens,
        indexer_max_chunk_size=max_model_len,
        indexer_head_dim=head_dim,
        compress_ratio=compress_ratio,
    )

    Indexer.prepare(metadata_baseline)

    if metadata_baseline.indexer_prefill_chunks is not None:
        num_baseline_chunks = len(metadata_baseline.indexer_prefill_chunks)
        print(f"✓ Created {num_baseline_chunks} chunk(s) (effectively non-chunked)")

    indexer._update_k_cache(k_fp8, k_scale, metadata_baseline)
    topk_indices_baseline = indexer.sparse_attn_indexer(
        metadata_baseline, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    print(f"✓ Non-chunked execution completed, shape: {topk_indices_baseline.shape}")

    # ========== Validation ==========
    print("\n=== Validation ===")

    # Use Jaccard similarity to handle ties (multiple indices with same value)
    num_exact_matches = 0
    num_high_similarity = 0
    total_similarity = 0.0

    for token_idx in range(total_tokens):
        chunked_indices = topk_indices_chunked[token_idx]
        baseline_indices = topk_indices_baseline[token_idx]

        # Filter out -1 (invalid) indices
        chunked_valid = chunked_indices[chunked_indices != -1]
        baseline_valid = baseline_indices[baseline_indices != -1]

        # Check if exactly the same
        if torch.equal(chunked_valid, baseline_valid):
            num_exact_matches += 1
            total_similarity += 1.0
            continue

        # Calculate set-based similarity (Jaccard index) to handle ties
        if chunked_valid.shape[0] > 0 or baseline_valid.shape[0] > 0:
            chunked_set = set(chunked_valid.cpu().tolist())
            baseline_set = set(baseline_valid.cpu().tolist())

            intersection = len(chunked_set & baseline_set)
            union = len(chunked_set | baseline_set)
            similarity = intersection / union if union > 0 else 0.0
            total_similarity += similarity

            if similarity >= 0.95:
                num_high_similarity += 1

    # Calculate statistics
    avg_similarity = total_similarity / total_tokens
    exact_match_ratio = num_exact_matches / total_tokens
    high_similarity_ratio = (num_exact_matches + num_high_similarity) / total_tokens

    print("  Results:")
    print(f"    Exact matches: {num_exact_matches}/{total_tokens} ({exact_match_ratio:.1%})")
    print(f"    High similarity (>=95%): {num_high_similarity} additional")
    print(f"    Overall high similarity ratio: {high_similarity_ratio:.1%}")
    print(f"    Average Jaccard similarity: {avg_similarity:.4f}")

    # Detailed mismatch analysis for low similarity cases
    if avg_similarity < 0.95:
        low_sim_count = 0
        cumulative_lens = torch.cat([torch.tensor([0]), seq_lens.cumsum(0)])

        for token_idx in range(total_tokens):
            chunked_indices = topk_indices_chunked[token_idx]
            baseline_indices = topk_indices_baseline[token_idx]

            chunked_valid = chunked_indices[chunked_indices != -1]
            baseline_valid = baseline_indices[baseline_indices != -1]

            if not torch.equal(chunked_valid, baseline_valid):
                chunked_set = set(chunked_valid.cpu().tolist())
                baseline_set = set(baseline_valid.cpu().tolist())
                intersection = len(chunked_set & baseline_set)
                union = len(chunked_set | baseline_set)
                similarity = intersection / union if union > 0 else 0.0

                if similarity < 0.9:
                    if low_sim_count < 5:  # Show first 5 low similarity cases
                        # Find which request this token belongs to
                        req_idx = (cumulative_lens <= token_idx).sum().item() - 1
                        local_token_idx = token_idx - cumulative_lens[req_idx].item()

                        print(
                            f"    Token {token_idx} (req {req_idx}, local pos {local_token_idx}): "
                            f"similarity {similarity:.3f}"
                        )
                        print(
                            f"      Chunked size: {len(chunked_set)}, Baseline size: {len(baseline_set)}"
                        )
                        print(f"      Intersection: {intersection}, Union: {union}")
                    low_sim_count += 1

        if low_sim_count > 5:
            print(f"    ... and {low_sim_count - 5} more tokens with low similarity")

    # Use Jaccard similarity threshold instead of exact match
    assert avg_similarity >= 0.9, (
        f"Chunked and non-chunked results differ significantly: avg similarity {avg_similarity:.4f} < 0.9"
    )

    print(f"\n✅ Test passed! {chunking_type} chunking produces highly similar results")
    print(
        f"   Config: chunk_size={chunk_size}, num_chunks={num_chunks}, "
        f"batch={batch_size}, seq_lens={seq_lens_list}"
    )


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("batch_size", [1, 16, 64])
@pytest.mark.parametrize("next_n", [1, 2, 4])
@pytest.mark.parametrize("index_topk", [2048])
@pytest.mark.parametrize("seq_len_range", [(2048, 8192), (512, 1024)])
def test_indexer_decode_custom_vs_fallback(
    batch_size,
    next_n,
    index_topk,
    seq_len_range,
    dsa_cache_manager,
):
    """
    Test that the production and Torch Top-K modules produce identical results
    in the decode phase of sparse_attn_indexer.

    This test validates:
    1. Custom CUDA top-k kernel (indexer_topk_decode) correctness
    2. Consistency with PyTorch fallback implementation
    3. Handling of decode scenarios with next_n > 1 (speculative decoding)
    4. Proper masking and handling of variable-length sequences

    Test scenarios:
    - Different batch sizes
    - Different next_n values (1, 2, 4 for speculative decode)
    - Variable sequence lengths (90% >= 2048 to test realistic long sequences)
    - Short sequences (512, 1024) to test the indexer skip functionality
    """
    torch.manual_seed(42)
    random.seed(42)

    # Test parameters
    heads, head_dim = 32, 128
    block_size = 64
    max_model_len = 16384
    layer_idx = 0
    min_seq_len, max_seq_len = seq_len_range
    enable_indexer_skip = max_seq_len <= 2048

    # Generate KV cache lengths
    if enable_indexer_skip:
        kv_lens = torch.randint(min_seq_len, max_seq_len, (batch_size,), dtype=torch.int32)
    else:
        # (90% >= 2048 to test realistic scenarios)
        kv_lens = torch.zeros(batch_size, dtype=torch.int32)
        is_long = torch.rand(batch_size) < 0.9

        num_long = is_long.sum().item()
        if num_long > 0:
            long_min = max(2048, min_seq_len)
            long_max = max(long_min + 1, max_seq_len)
            kv_lens[is_long] = torch.randint(long_min, long_max, (num_long,), dtype=torch.int32)

        num_short = (~is_long).sum().item()
        if num_short > 0:
            short_max = min(2048, max_seq_len)
            if short_max > min_seq_len:
                kv_lens[~is_long] = torch.randint(
                    min_seq_len, short_max, (num_short,), dtype=torch.int32
                )
            else:
                kv_lens[~is_long] = torch.randint(
                    max(2048, min_seq_len), max(2049, max_seq_len), (num_short,), dtype=torch.int32
                )

    seq_lens = torch.full((batch_size,), next_n, dtype=torch.int32)
    num_gen_tokens = batch_size * next_n
    num_cached_tokens = kv_lens.tolist()

    # Create cache manager and indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    # Allocate blocks for all sequences (including historical + new tokens)
    request_ids = list(range(batch_size))
    final_lens = kv_lens + next_n  # Historical + new decode tokens
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=final_lens.tolist(), is_gen=False
    )

    # Populate KV cache with historical context
    total_context_tokens = kv_lens.sum().item()
    k_context_bf16 = torch.randn(
        (total_context_tokens, head_dim), device="cuda", dtype=torch.bfloat16
    )
    k_context_fp8, k_context_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_context_bf16)

    metadata_context = _create_mock_metadata(
        request_ids=request_ids,
        batch_size=batch_size,
        num_contexts=batch_size,
        num_generations=0,
        seq_lens=kv_lens.clone(),
        kv_lens=kv_lens.clone(),
        num_cached_tokens=[0] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=total_context_tokens,
        num_tokens=total_context_tokens,
        max_draft_tokens=next_n - 1,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata_context)
    indexer._update_k_cache(k_context_fp8, k_context_scale, metadata_context)

    # Generate decode phase test data
    q = torch.randn((num_gen_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k_gen_bf16 = torch.randn((num_gen_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((num_gen_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((num_gen_tokens, 4096), device="cuda", dtype=torch.bfloat16)

    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_gen_bf16)

    metadata_gen_write = _create_mock_metadata(
        request_ids=request_ids,
        batch_size=batch_size,
        num_contexts=0,
        num_generations=batch_size,
        seq_lens=seq_lens.clone(),
        kv_lens=final_lens.clone(),
        num_cached_tokens=num_cached_tokens,
        cache_manager=cache_manager,
        num_ctx_tokens=0,
        num_tokens=num_gen_tokens,
        max_draft_tokens=next_n - 1,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata_gen_write)
    indexer._update_k_cache(k_fp8, k_scale, metadata_gen_write)

    # Test with custom CUDA kernel
    metadata_custom = _create_mock_metadata(
        request_ids,
        batch_size,
        0,
        batch_size,
        seq_lens.clone(),
        final_lens.clone(),
        num_cached_tokens,
        cache_manager,
        0,
        num_gen_tokens,
        max_model_len,
        max_draft_tokens=next_n - 1,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_custom)
    indexer._update_k_cache(k_fp8, k_scale, metadata_custom)

    try:
        topk_indices_custom = indexer.sparse_attn_indexer(
            metadata_custom, hidden_states, q_fp8, k_fp8, k_scale, weights
        )
    except Exception as e:
        pytest.skip(f"Custom topk not available: {e}")
        return

    # Test with PyTorch fallback
    metadata_fallback = _create_mock_metadata(
        request_ids,
        batch_size,
        0,
        batch_size,
        seq_lens.clone(),
        final_lens.clone(),
        num_cached_tokens,
        cache_manager,
        0,
        num_gen_tokens,
        max_model_len,
        max_draft_tokens=next_n - 1,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_fallback)
    indexer._update_k_cache(k_fp8, k_scale, metadata_fallback)
    _set_torch_top_k(indexer)
    topk_indices_fallback = indexer.sparse_attn_indexer(
        metadata_fallback, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    # Test with indexer skip enabled
    topk_indices_skip = None
    if enable_indexer_skip:
        metadata_skip = _create_mock_metadata(
            request_ids,
            batch_size,
            0,
            batch_size,
            seq_lens.clone(),
            final_lens.clone(),
            num_cached_tokens,
            cache_manager,
            0,
            num_gen_tokens,
            max_model_len,
            max_draft_tokens=next_n - 1,
            enable_indexer_skip=True,
            indexer_head_dim=head_dim,
        )

        Indexer.prepare(metadata_skip)
        indexer._update_k_cache(k_fp8, k_scale, metadata_skip)

        try:
            topk_indices_skip = indexer.sparse_attn_indexer(
                metadata_skip, hidden_states, q_fp8, k_fp8, k_scale, weights
            )
        except Exception as e:
            raise RuntimeError(f"Error when testing indexer skip: {e}")

    # Validation
    ## Custom vs fallback
    num_ctx_tokens = 0
    custom_decode = topk_indices_custom[num_ctx_tokens : num_ctx_tokens + num_gen_tokens, :]
    fallback_decode = topk_indices_fallback[num_ctx_tokens : num_ctx_tokens + num_gen_tokens, :]
    num_exact_matches, total_similarity, _ = validate_topk_indices(
        custom_decode, fallback_decode, num_gen_tokens
    )
    avg_similarity = total_similarity / num_gen_tokens
    assert avg_similarity >= 0.95, (
        f"Decode custom vs fallback differ: avg similarity {avg_similarity:.4f} < 0.95"
    )
    ## Custom vs skip
    if enable_indexer_skip:
        skip_decode = topk_indices_skip[num_ctx_tokens : num_ctx_tokens + num_gen_tokens, :]
        num_exact_matches, total_similarity, _ = validate_topk_indices(
            custom_decode, skip_decode, num_gen_tokens
        )
        avg_similarity = total_similarity / num_gen_tokens
        assert avg_similarity >= 0.95, (
            f"Decode custom vs skip differ: avg similarity {avg_similarity:.4f} < 0.95"
        )


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("step0_mode", ["gen", "context"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_indexer_decode_mtp_topk_reuse(step0_mode, batch_size, dsa_cache_manager):
    """Verify mtp_index_share: draft step 0 stashes each request's last-token
    Top-K and draft steps > 0 reuse it verbatim (bit-exact), across > 1 draft
    step. Covers both step-0 shapes: "gen" (steady state, next_n > 1) and
    "context" (the first gen round after prefill, which runs the context path).
    Step-0 Top-K correctness is covered by test_indexer_decode_custom_vs_fallback.

    The reuse steps run with the MQA-logits schedule marked stale and poisoned,
    as the draft loop leaves it before an index-shared step; reuse must not read
    it, and a step that computes Top-K on it must raise instead.
    """
    torch.manual_seed(7)
    heads, head_dim, block_size = 32, 128, 64
    max_model_len, index_topk, kv_len = 16384, 2048, 4096
    step0_next_n = 2 if step0_mode == "gen" else 1
    num_reuse_steps = 2
    # md=1: on SM100, max_draft_tokens 2/>3 triggers the mock's expanded-MTP-buffer
    # path, which assumes num_gen_tokens == num_generations * (1 + md).
    md = 1

    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=0)
    indexer.mtp_index_share = True

    request_ids = list(range(batch_size))
    kv_lens = torch.full((batch_size,), kv_len, dtype=torch.int32)
    reserve = (kv_lens + step0_next_n + num_reuse_steps).tolist()
    cache_manager.add_dummy_requests(
        request_ids=request_ids,
        token_nums=reserve,
        is_gen=False,
    )

    def make_inputs(n_tokens):
        q = torch.randn((n_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        k = torch.randn((n_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
        k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)
        w = torch.randn((n_tokens, heads), device="cuda", dtype=torch.float32)
        h = torch.randn((n_tokens, 4096), device="cuda", dtype=torch.bfloat16)
        return h, q, k_fp8, k_scale, w

    # Draft step 0: compute Top-K and stash each request's last-token row.
    if step0_mode == "gen":
        # Populate historical context so step 0 is a steady-state gen batch.
        ctx_k = torch.randn((kv_lens.sum().item(), head_dim), device="cuda", dtype=torch.bfloat16)
        ctx_k_fp8, ctx_k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(ctx_k)
        meta_ctx = _create_mock_metadata(
            request_ids,
            batch_size,
            batch_size,
            0,
            kv_lens.clone(),
            kv_lens.clone(),
            [0] * batch_size,
            cache_manager,
            kv_lens.sum().item(),
            kv_lens.sum().item(),
            max_draft_tokens=md,
        )
        Indexer.prepare(meta_ctx)
        indexer._update_k_cache(ctx_k_fp8, ctx_k_scale, meta_ctx)

        step0_tokens = batch_size * step0_next_n
        meta0 = _create_mock_metadata(
            request_ids,
            batch_size,
            0,
            batch_size,
            torch.full((batch_size,), step0_next_n, dtype=torch.int32),
            (kv_lens + step0_next_n).clone(),
            kv_lens.tolist(),
            cache_manager,
            0,
            step0_tokens,
            max_model_len,
            max_draft_tokens=md,
        )
        Indexer.prepare(meta0)
    else:  # context: first gen round -- step 0 runs the context/prefill path.
        step0_tokens = kv_lens.sum().item()
        meta0 = _create_mock_metadata(
            request_ids,
            batch_size,
            batch_size,
            0,
            kv_lens.clone(),
            kv_lens.clone(),
            [0] * batch_size,
            cache_manager,
            step0_tokens,
            step0_tokens,
            max_model_len,
            max_draft_tokens=md,
        )
        Indexer.prepare(meta0)
        # context stash branch reads seq_lens_cuda (a read-only property); set its backing field.
        meta0._seq_lens_cuda = kv_lens.clone().cuda()

    meta0.in_mtp_draft_loop = True
    # Step 0 computes (does not skip) Top-K; the reuse gate reads this directly.
    meta0.indexer_skip_topk = False
    h0, q0, k0_fp8, k0_scale, w0 = make_inputs(step0_tokens)
    indexer._update_k_cache(k0_fp8, k0_scale, meta0)
    try:
        topk0 = indexer.sparse_attn_indexer(meta0, h0, q0, k0_fp8, k0_scale, w0)
    except Exception as e:
        pytest.skip(f"Custom topk not available: {e}")
        return

    if step0_mode == "gen":
        expected_rows = topk0[step0_next_n - 1 :: step0_next_n, :]
    else:
        ctx_last = torch.cumsum(kv_lens.to(torch.long), dim=0).cuda() - 1
        expected_rows = topk0[ctx_last, :]

    stash = meta0.shared_topk_indices
    assert stash is not None, "Step 0 should stash shared_topk_indices"
    assert stash.shape[0] == batch_size
    assert torch.equal(stash, expected_rows), f"{step0_mode} step-0 stash mismatch"

    # Draft steps 1..N: reuse the stash verbatim (next_n=1, skip_topk).
    for step in range(1, num_reuse_steps + 1):
        prior = step0_next_n + (step - 1)
        meta = _create_mock_metadata(
            request_ids,
            batch_size,
            0,
            batch_size,
            torch.ones(batch_size, dtype=torch.int32),
            (kv_lens + prior + 1).clone(),
            (kv_lens + prior).tolist(),
            cache_manager,
            0,
            batch_size,
            max_model_len,
            max_draft_tokens=md,
        )
        Indexer.prepare(meta)
        meta.in_mtp_draft_loop = True
        meta.shared_topk_indices = stash
        meta.indexer_skip_topk = True
        meta.indexer_schedule_stale = True
        meta.scheduler_metadata_buffer.fill_(-1)
        meta.scheduler_metadata_buffer_full_next_n.fill_(-1)
        meta.kv_lens_cuda_2d.fill_(-1)
        hs, qs, ks_fp8, ks_scale, ws = make_inputs(batch_size)
        indexer._update_k_cache(ks_fp8, ks_scale, meta)
        topk = indexer.sparse_attn_indexer(meta, hs, qs, ks_fp8, ks_scale, ws)
        assert torch.equal(topk, stash[:batch_size, :]), (
            f"{step0_mode} draft reuse step {step} should copy the stash 1:1 (next_n=1)"
        )
        meta.indexer_skip_topk = False
        with pytest.raises(RuntimeError, match="stale"):
            indexer.sparse_attn_indexer(meta, hs, qs, ks_fp8, ks_scale, ws)


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("index_topk", [2048])
@pytest.mark.parametrize("chunk_size", [1024, 2048])
def test_indexer_prefill_chunked_custom_vs_fallback(
    batch_size,
    index_topk,
    chunk_size,
    dsa_cache_manager,
):
    """
    Test chunked prefill: production Top-K vs Torch Top-K
    with metadata.indexer_prefill_chunks != None.

    This test validates:
    1. Custom CUDA top-k kernel (indexer_topk_prefill) correctness in chunked mode
    2. Consistency with PyTorch fallback implementation
    3. Proper handling of multiple chunks
    4. Correct masking and local index computation per chunk
    """
    torch.manual_seed(42)
    random.seed(42)

    # Test parameters
    heads, head_dim = 32, 128
    block_size = 64
    max_model_len = 16384
    layer_idx = 0

    # Generate variable sequence lengths to trigger chunking
    min_seq_len = chunk_size // 2
    max_seq_len = chunk_size * 3
    seq_lens = torch.randint(min_seq_len, max_seq_len, (batch_size,), dtype=torch.int32)
    total_tokens = seq_lens.sum().item()

    # Create cache manager and indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    # Allocate cache blocks
    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=seq_lens.tolist(), is_gen=False
    )

    # Generate test data
    q = torch.randn((total_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((total_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((total_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((total_tokens, 4096), device="cuda", dtype=torch.bfloat16)

    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)

    # Test with custom CUDA kernel
    metadata_custom = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        seq_lens.clone(),
        seq_lens.clone(),
        [0] * batch_size,
        cache_manager,
        total_tokens,
        total_tokens,
        chunk_size,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_custom)
    indexer._update_k_cache(k_fp8, k_scale, metadata_custom)

    assert metadata_custom.indexer_prefill_chunks is not None

    try:
        topk_indices_custom = indexer.sparse_attn_indexer(
            metadata_custom, hidden_states, q_fp8, k_fp8, k_scale, weights
        )
    except Exception as e:
        pytest.skip(f"Custom topk not available: {e}")
        return

    # Test with PyTorch fallback
    metadata_fallback = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        seq_lens.clone(),
        seq_lens.clone(),
        [0] * batch_size,
        cache_manager,
        total_tokens,
        total_tokens,
        chunk_size,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_fallback)
    indexer._update_k_cache(k_fp8, k_scale, metadata_fallback)
    _set_torch_top_k(indexer)
    topk_indices_fallback = indexer.sparse_attn_indexer(
        metadata_fallback, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    # Validation
    num_exact_matches, total_similarity, _ = validate_topk_indices(
        topk_indices_custom, topk_indices_fallback, total_tokens
    )
    avg_similarity = total_similarity / total_tokens
    assert avg_similarity >= 0.95, (
        f"Chunked prefill differ: avg similarity {avg_similarity:.4f} < 0.95"
    )


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("index_topk", [2048])
@pytest.mark.parametrize("seq_len_range", [(1, 512)])
def test_indexer_prefill_single_pass_custom_vs_fallback(
    batch_size,
    index_topk,
    seq_len_range,
    dsa_cache_manager,
):
    """
    Test single-pass prefill: production Top-K vs Torch Top-K
    with metadata.indexer_prefill_chunks == None (else branch).
    """
    torch.manual_seed(42)
    random.seed(42)

    heads, head_dim = 32, 128
    block_size = 64
    max_model_len = 16384
    layer_idx = 0
    min_seq_len, max_seq_len = seq_len_range

    # Generate variable context lengths per sequence
    seq_lens = torch.randint(min_seq_len, max_seq_len, (batch_size,), dtype=torch.int32)
    total_tokens = seq_lens.sum().item()

    # Create cache manager and indexer
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=seq_lens.tolist(), is_gen=False
    )

    # Generate test data
    q = torch.randn((total_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((total_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((total_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((total_tokens, 4096), device="cuda", dtype=torch.bfloat16)

    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)

    # Test with custom CUDA kernel
    metadata_custom = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        seq_lens.clone(),
        seq_lens.clone(),
        [0] * batch_size,
        cache_manager,
        total_tokens,
        total_tokens,
        max_model_len,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_custom)
    indexer._update_k_cache(k_fp8, k_scale, metadata_custom)
    # Force single-pass path by setting indexer_prefill_chunks to None
    metadata_custom.indexer_prefill_chunks = None

    try:
        topk_indices_custom = indexer.sparse_attn_indexer(
            metadata_custom, hidden_states, q_fp8, k_fp8, k_scale, weights
        )
    except Exception as e:
        pytest.skip(f"Custom topk not available: {e}")
        return

    # Test with PyTorch fallback
    metadata_fallback = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        seq_lens.clone(),
        seq_lens.clone(),
        [0] * batch_size,
        cache_manager,
        total_tokens,
        total_tokens,
        max_model_len,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata_fallback)
    indexer._update_k_cache(k_fp8, k_scale, metadata_fallback)
    # Force single-pass path by setting indexer_prefill_chunks to None
    metadata_fallback.indexer_prefill_chunks = None

    _set_torch_top_k(indexer)
    topk_indices_fallback = indexer.sparse_attn_indexer(
        metadata_fallback, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    # Test with indexer skip enabled
    metadata_skip = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        seq_lens.clone(),
        seq_lens.clone(),
        [0] * batch_size,
        cache_manager,
        total_tokens,
        total_tokens,
        max_model_len,
        enable_indexer_skip=True,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(metadata_skip)
    indexer._update_k_cache(k_fp8, k_scale, metadata_skip)
    metadata_skip.indexer_prefill_chunks = None
    indexer.top_k = TopK(
        index_topk,
        prefill_implementation=TopKImplementation.CUDA_RADIX,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=False,
    )
    metadata_skip.gvr_prior_indices = torch.zeros(
        (cache_manager.num_local_layers, batch_size, index_topk),
        device="cuda",
        dtype=torch.int32,
    )

    try:
        topk_indices_skip = indexer.sparse_attn_indexer(
            metadata_skip, hidden_states, q_fp8, k_fp8, k_scale, weights
        )
    except Exception as e:
        raise RuntimeError(f"Indexer skip not available: {e}")

    last_rows = torch.cumsum(metadata_skip.seq_lens[:batch_size], dim=0) - 1
    local_layer = cache_manager.layer_offsets[layer_idx]
    torch.testing.assert_close(
        metadata_skip.gvr_prior_indices[local_layer, :batch_size],
        topk_indices_skip[last_rows],
    )

    # Validation
    ## Custom vs fallback
    num_exact_matches, total_similarity, _ = validate_topk_indices(
        topk_indices_custom, topk_indices_fallback, total_tokens
    )
    avg_similarity = total_similarity / total_tokens
    assert avg_similarity >= 0.95, (
        f"Single-pass prefill differ: avg similarity {avg_similarity:.4f} < 0.95"
    )
    ## Custom vs skip
    num_exact_matches, total_similarity, _ = validate_topk_indices(
        topk_indices_custom, topk_indices_skip, total_tokens
    )
    avg_similarity = total_similarity / total_tokens
    assert avg_similarity >= 0.95, (
        f"Single-pass prefill differ: avg similarity {avg_similarity:.4f} < 0.95"
    )


@skip_pre_hopper
@pytest.mark.parametrize("enable_indexer_skip", [True, False])
def test_indexer_topk_multi_request_with_different_cache(enable_indexer_skip, dsa_cache_manager):
    """
    Test that custom topk kernel handles multi-request batches with different cached amounts.
    """
    torch.manual_seed(42)

    # Parameters matching your problematic case
    batch_size = 2
    heads, head_dim = 64, 128
    block_size = 64
    index_topk = 2048
    max_model_len = 10240
    layer_idx = 0

    # Critical: different cached amounts
    seq_lens = [256, 237]  # NEW tokens
    if enable_indexer_skip:
        cached_tokens = [256, 584]  # Req0: no cache, Req1: short cache
    else:
        cached_tokens = [0, 3584]  # Req0: no cache, Req1: large cache
    total_kv_lens = [seq_lens[i] + cached_tokens[i] for i in range(batch_size)]
    total_tokens = sum(seq_lens)

    print("\n=== Test: Multi-request with different cache ===")
    print(f"  Req0: {cached_tokens[0]} cached + {seq_lens[0]} new = {total_kv_lens[0]} total")
    print(f"  Req1: {cached_tokens[1]} cached + {seq_lens[1]} new = {total_kv_lens[1]} total")

    # Create cache manager
    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    # Allocate blocks
    request_ids = [0, 1]
    cache_manager.add_dummy_requests(request_ids, total_kv_lens, is_gen=False)

    # Generate test data
    q = torch.randn((total_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((total_tokens, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((total_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((total_tokens, 4096), device="cuda", dtype=torch.bfloat16)

    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)

    # Create metadata with chunked prefill enabled
    metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.tensor(total_kv_lens, dtype=torch.int32),
        cached_tokens,
        cache_manager,
        total_tokens,
        total_tokens,
        indexer_max_chunk_size=32768,
        enable_context_mla_with_cached_kv=True,
        indexer_head_dim=head_dim,
    )

    Indexer.prepare(metadata)
    if not enable_indexer_skip:
        assert metadata.slot_mapping_fp8_fullkv is not metadata.slot_mapping_fp8
        assert metadata.slot_mapping_scale_fullkv is not metadata.slot_mapping_scale
    indexer._update_k_cache(k_fp8, k_scale, metadata)

    # Test custom kernel
    topk_custom = indexer.sparse_attn_indexer(
        metadata, hidden_states, q_fp8, k_fp8, k_scale, weights
    ).clone()

    # Test fallback
    _set_torch_top_k(indexer)
    topk_fallback = indexer.sparse_attn_indexer(
        metadata, hidden_states, q_fp8, k_fp8, k_scale, weights
    )

    # Test with indexer skip enabled
    topk_indices_skip = None
    if enable_indexer_skip:
        metadata_skip = _create_mock_metadata(
            request_ids,
            batch_size,
            batch_size,
            0,
            torch.tensor(seq_lens, dtype=torch.int32),
            torch.tensor(total_kv_lens, dtype=torch.int32),
            cached_tokens,
            cache_manager,
            total_tokens,
            total_tokens,
            indexer_max_chunk_size=32768,
            enable_context_mla_with_cached_kv=True,
            enable_indexer_skip=True,
            indexer_head_dim=head_dim,
        )
        Indexer.prepare(metadata_skip)
        indexer._update_k_cache(k_fp8, k_scale, metadata_skip)
        topk_indices_skip = indexer.sparse_attn_indexer(
            metadata_skip, hidden_states, q_fp8, k_fp8, k_scale, weights
        )

    # Validate: custom and fallback should match
    print("\n=== Validation ===")

    print("Checking for invalid negative indices:")
    for tok_id in [0, 255, 256, 492]:  # First/last of each request
        num_valid_custom = (topk_custom[tok_id] >= 0).sum().item()
        num_valid_fallback = (topk_fallback[tok_id] >= 0).sum().item()
        min_val_custom = topk_custom[tok_id].min().item()
        min_val_fallback = topk_fallback[tok_id].min().item()

        has_invalid = min_val_custom < -1
        if has_invalid or num_valid_custom != num_valid_fallback:
            print(f"  Token {tok_id}: custom={num_valid_custom}, fallback={num_valid_fallback}")
            print(f"    Custom min={min_val_custom}, Fallback min={min_val_fallback}")
            if has_invalid:
                print("    ⚠️ INVALID: Custom has negative indices < -1 (kernel bug!)")

    # Check tokens with large windows (>= 2048) should have exactly 2048 valid indices
    print("\n=== Check: Large windows must have 2048 valid ===")
    from tensorrt_llm._torch.attention.backends.sparse.dsa import (
        compute_cu_seqlen_kv_bounds_with_cache,
    )

    host_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device="cpu")
    host_cached = torch.tensor(cached_tokens, dtype=torch.int32, device="cpu")
    cu_ks, cu_ke = compute_cu_seqlen_kv_bounds_with_cache(
        host_seq_lens, batch_size, total_tokens, host_cached
    )

    for tok_id in range(total_tokens):
        window_size = (cu_ke[tok_id] - cu_ks[tok_id]).item()
        if window_size >= index_topk:
            num_valid = (topk_custom[tok_id] >= 0).sum().item()
            num_valid_fallback = (topk_fallback[tok_id] >= 0).sum().item()
            assert num_valid_fallback == index_topk, (
                f"[Fallback] Token {tok_id}: window={window_size}, "
                f"but only {num_valid_fallback}/{index_topk} valid indices"
            )
            assert num_valid == index_topk, (
                f"[Custom Topk] Token {tok_id}: window={window_size}, but only {num_valid}/{index_topk} valid indices"
            )

    print(f"  ✓ All large-window tokens have {index_topk} valid indices")

    # Validation
    num_exact_matches, total_similarity, min_similarity = validate_topk_indices(
        topk_custom, topk_fallback, total_tokens
    )
    avg_similarity = total_similarity / total_tokens
    print(f"  Exact matches: {num_exact_matches}/{total_tokens}")
    print(f"  Similarity - Min: {min_similarity:.4f}, Avg: {avg_similarity:.4f}")

    assert avg_similarity >= 0.95, (
        f"Custom vs fallback differ: avg similarity {avg_similarity:.4f} < 0.95"
    )

    if enable_indexer_skip:
        num_exact_matches, total_similarity, min_similarity = validate_topk_indices(
            topk_custom, topk_indices_skip, total_tokens
        )
        avg_similarity = total_similarity / total_tokens
        print(f"  Exact matches: {num_exact_matches}/{total_tokens}")
        print(f"  Similarity - Min: {min_similarity:.4f}, Avg: {avg_similarity:.4f}")
        assert avg_similarity >= 0.95, (
            f"Custom vs indexer skip differ: avg similarity {avg_similarity:.4f} < 0.95"
        )


def _mla_prefill_reuse_case(monkeypatch, dsa_cache_manager):
    """Build a reuse-hit MLA chunked-prefill batch; return a runner over it.

    Four context requests bring few new tokens each on top of long cached
    prefixes. The runner prepares the batch with a given packed-logits budget
    (and optionally a TP mapping) and returns the planned chunks and top-k.
    """
    torch.manual_seed(0)
    heads, head_dim = 64, 128
    block_size = 64
    index_topk = 2048
    max_model_len = 10240

    seq_lens = [237, 300, 256, 199]
    cached_tokens = [3584, 3072, 0, 4096]
    batch_size = len(seq_lens)
    total_kv_lens = [s + c for s, c in zip(seq_lens, cached_tokens)]
    total_tokens = sum(seq_lens)

    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=max_model_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=0)
    request_ids = list(range(batch_size))
    cache_manager.add_dummy_requests(request_ids, total_kv_lens, is_gen=False)

    # Write distinct K for every position first, so the cached prefixes hold
    # real values rather than ties that either chunking may break differently.
    k_full = torch.randn((sum(total_kv_lens), head_dim), device="cuda", dtype=torch.bfloat16)
    k_full_fp8, k_full_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k_full)
    fill_metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        batch_size,
        0,
        torch.tensor(total_kv_lens, dtype=torch.int32),
        torch.tensor(total_kv_lens, dtype=torch.int32),
        [0] * batch_size,
        cache_manager,
        sum(total_kv_lens),
        sum(total_kv_lens),
        indexer_max_chunk_size=32768,
        indexer_head_dim=head_dim,
    )
    Indexer.prepare(fill_metadata)
    indexer._update_k_cache(k_full_fp8, k_full_scale, fill_metadata)

    # The new tokens are the tail of each request's sequence.
    kv_starts = [sum(total_kv_lens[:i]) for i in range(batch_size)]
    new_rows = torch.cat(
        [
            torch.arange(start + cached, start + cached + new)
            for start, cached, new in zip(kv_starts, cached_tokens, seq_lens)
        ]
    ).cuda()
    k = k_full[new_rows]
    q = torch.randn((total_tokens, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((total_tokens, heads), device="cuda", dtype=torch.float32)
    hidden_states = torch.randn((total_tokens, 4096), device="cuda", dtype=torch.bfloat16)
    q_fp8 = q.to(torch.float8_e4m3fn)
    k_fp8, k_scale = fp8_utils.fp8_quantize_1x128_sf_transpose(k)

    def run(elem_budget, mapping=None):
        monkeypatch.setattr(dsa_indexer, "_INDEXER_PACKED_LOGITS_ELEM_BUDGET", elem_budget)
        metadata = _create_mock_metadata(
            request_ids,
            batch_size,
            batch_size,
            0,
            torch.tensor(seq_lens, dtype=torch.int32),
            torch.tensor(total_kv_lens, dtype=torch.int32),
            cached_tokens,
            cache_manager,
            total_tokens,
            total_tokens,
            indexer_max_chunk_size=32768,
            enable_context_mla_with_cached_kv=True,
            indexer_head_dim=head_dim,
        )
        metadata.mapping = mapping
        Indexer.prepare(metadata)
        indexer._update_k_cache(k_fp8, k_scale, metadata)
        topk = indexer.sparse_attn_indexer(
            metadata, hidden_states, q_fp8, k_fp8, k_scale, weights
        ).clone()
        return metadata, topk

    return run, seq_lens, total_kv_lens, total_tokens


@skip_pre_hopper
def test_indexer_mla_prefill_groups_requests_by_logits_budget(monkeypatch, dsa_cache_manager):
    """Grouping reuse-hit requests into separate chunks must not change top-k.

    Under MLA chunked prefill, packing every context request into one indexer
    chunk makes its logits [sum(new tokens) x sum(cached + new KV)]. With
    prefix reuse each request brings few new tokens but a long cached context,
    so that product grows with the square of the request count. The budget
    splits such batches; each query row still scores only its own request's
    window, so the selected indices must match the packed run.
    """
    run, seq_lens, total_kv_lens, total_tokens = _mla_prefill_reuse_case(
        monkeypatch, dsa_cache_manager
    )
    packed_metadata, topk_packed = run(1 << 62)
    split_metadata, topk_split = run(0)
    packed_chunks = packed_metadata.indexer_prefill_chunks
    split_chunks = split_metadata.indexer_prefill_chunks

    assert len(packed_chunks) == 1
    assert len(split_chunks) == len(seq_lens)
    q_start = kv_start = 0
    for chunk, q_len, kv_len in zip(split_chunks, seq_lens, total_kv_lens):
        assert (chunk.token_start, chunk.token_end) == (q_start, q_start + q_len)
        assert (chunk.k_token_start, chunk.k_token_end) == (kv_start, kv_start + kv_len)
        q_start += q_len
        kv_start += kv_len

    # Top-k order within a row is unspecified; the selected sets must be equal.
    _, _, min_similarity = validate_topk_indices(topk_split, topk_packed, total_tokens)
    assert min_similarity == 1.0, f"split vs packed select different indices: {min_similarity}"


@skip_pre_hopper
@pytest.mark.parametrize("tp_size", [2, 4])
def test_indexer_mla_prefill_tp_split_matches_unsplit(monkeypatch, tp_size, dsa_cache_manager):
    """Splitting a grouped MLA prefill batch across TP ranks must not change top-k.

    Each emulated rank plans chunks for its share of the context queries only,
    including requests cut at the share boundaries, and all-gathers its top-k
    rows once. Concatenating the gathered shares must reproduce the top-k of
    the unsplit run.
    """
    run, seq_lens, _, total_tokens = _mla_prefill_reuse_case(monkeypatch, dsa_cache_manager)
    # Pairs of requests fit the budget. With TP2 the second rank's share holds
    # a cut request followed by two whole ones grouped into one chunk; with TP4
    # every share is too short to hold two whole requests.
    elem_budget = 600 * 8000
    request_bounds = [sum(seq_lens[:i]) for i in range(1, len(seq_lens))]
    _, topk_unsplit = run(elem_budget)

    def _mock_prefill_split_threshold(metadata: DSAtrtllmAttentionMetadata) -> int:
        return 1

    monkeypatch.setattr(dsa_indexer, "_prefill_q_split_threshold", _mock_prefill_split_threshold)
    gathered = []

    def fake_allgather(tensor, mapping, dim=-1, sizes=None):
        gathered.append((mapping.tp_rank, tensor.clone(), list(sizes)))
        return torch.full(
            (sum(sizes), *tensor.shape[1:]), -2, dtype=tensor.dtype, device=tensor.device
        )

    monkeypatch.setattr(dsa_indexer, "allgather", fake_allgather)
    expected_sizes = [
        (r + 1) * total_tokens // tp_size - r * total_tokens // tp_size for r in range(tp_size)
    ]
    has_grouped_chunk = False
    for rank in range(tp_size):
        mapping = Mapping(world_size=tp_size, rank=rank, tp_size=tp_size, pp_size=1)
        metadata, _ = run(elem_budget, mapping)
        q_begin, q_end, q_sizes = metadata.indexer_prefill_q_split
        assert q_sizes == expected_sizes
        assert (q_begin, q_end) == (sum(expected_sizes[:rank]), sum(expected_sizes[: rank + 1]))
        chunks = metadata.indexer_prefill_chunks
        assert [(c.token_start, c.token_end) for c in chunks] == list(
            zip([q_begin] + [c.token_end for c in chunks[:-1]], [c.token_end for c in chunks])
        )
        assert chunks[0].token_start == q_begin and chunks[-1].token_end == q_end
        has_grouped_chunk |= any(
            c.token_start < bound < c.token_end for c in chunks for bound in request_bounds
        )

    assert has_grouped_chunk == (tp_size == 2)
    assert [rank for rank, _, _ in gathered] == list(range(tp_size)), "one allgather per rank"
    topk_split = torch.cat([rows for _, rows, _ in gathered])
    _, _, min_similarity = validate_topk_indices(topk_split, topk_unsplit, total_tokens)
    assert min_similarity == 1.0, f"TP split vs unsplit select different indices: {min_similarity}"


@pytest.mark.cpu_only
class TestPrepareRestoreAttnMetadataForDraftReplay:
    """Tests for prepare_attn_metadata_for_draft_replay and
    restore_attn_metadata_after_draft_replay."""

    @staticmethod
    def _make_mock_metadata():
        """Create a mock attention metadata object with KV cache block offsets."""
        meta = Mock()
        meta.enable_flash_mla = False
        meta.kv_cache_manager = Mock(name="target_kv_cache_manager")
        meta.kv_cache_block_offsets = torch.tensor([10, 20, 30])
        meta.host_kv_cache_block_offsets = torch.tensor([10, 20, 30])
        meta.draft_kv_cache_block_offsets = torch.tensor([100, 200, 300])
        meta.prepare_for_draft_forward.return_value = None
        meta.draft_replay_swapped_attrs = {}
        for helper in ("record_draft_swap", "swap_for_draft", "restore_draft_swaps"):
            setattr(meta, helper, functools.partial(getattr(TrtllmAttentionMetadata, helper), meta))
        return meta

    @staticmethod
    def _make_mock_draft_manager():
        """Create a mock draft KV cache manager with host block offsets."""
        return SimpleNamespace(host_kv_cache_block_offsets=torch.tensor([100, 200, 300]))

    def test_prepare_swaps_and_restore_recovers(self):
        """Test that prepare swaps KV manager and restore recovers original state."""
        meta = self._make_mock_metadata()
        mgr = self._make_mock_draft_manager()
        # DeepSeek-V4 metadata inherits DSA metadata, while its manager exposes
        # index_head_dim without implementing DSA's full page-mapping contract.
        mgr.index_head_dim = 128
        mgr.get_pool_block_indices = Mock()
        mgr.indexer_k_cache_page_scale = 1
        original_kv_mgr = meta.kv_cache_manager
        original_offsets = meta.kv_cache_block_offsets.clone()
        original_host_offsets = meta.host_kv_cache_block_offsets.clone()

        def is_attn_metadata(obj, cls):
            if cls in (TrtllmAttentionMetadata, DSAtrtllmAttentionMetadata):
                return obj is meta
            return builtins.isinstance(obj, cls)

        with patch(
            "tensorrt_llm._torch.speculative.interface.isinstance",
            side_effect=is_attn_metadata,
        ):
            saved = prepare_attn_metadata_for_draft_replay(meta, mgr)

        assert saved is not None
        assert meta.draft_replay_swapped_attrs["kv_cache_manager"] is original_kv_mgr
        assert meta.kv_cache_manager is mgr
        assert "saved_backend_state" not in saved
        meta.prepare_for_draft_forward.assert_called_once_with()

        restore_attn_metadata_after_draft_replay(meta, saved)

        assert meta.kv_cache_manager is original_kv_mgr
        torch.testing.assert_close(meta.kv_cache_block_offsets, original_offsets)
        torch.testing.assert_close(meta.host_kv_cache_block_offsets, original_host_offsets)
        meta.restore_after_draft_forward.assert_called_once_with(None)

    def test_native_dsa_replay_swaps_and_restores_buffers(self):
        """Switch native DSA metadata to draft buffers and restore it."""
        meta = self._make_mock_metadata()
        mgr = object.__new__(DSACacheManagerV2)
        mgr.kv_connector_manager = None
        mgr.is_estimating_kv_cache = False
        mgr.host_kv_cache_block_offsets = torch.tensor([100, 200, 300])
        meta.enable_context_mla_with_cached_kv = False
        meta._invalidate_pool_view_cache = Mock()
        buffer_pairs = {
            "host_indexer_k_cache_block_offsets": "host_draft_indexer_k_cache_block_offsets",
            "indexer_k_cache_block_offsets": "draft_indexer_k_cache_block_offsets",
            "host_slot_mapping_fp8": "host_draft_slot_mapping_fp8",
            "host_slot_mapping_scale": "host_draft_slot_mapping_scale",
            "slot_mapping_fp8": "draft_slot_mapping_fp8",
            "slot_mapping_scale": "draft_slot_mapping_scale",
            "block_table": "draft_block_table",
            "block_table_expanded": "draft_block_table_expanded",
        }
        target_buffers = {}
        draft_buffers = {}
        for target_name, draft_name in buffer_pairs.items():
            target_buffers[target_name] = object()
            draft_buffers[target_name] = object()
            setattr(meta, target_name, target_buffers[target_name])
            setattr(meta, draft_name, draft_buffers[target_name])
        del meta.slot_mapping_fp8_fullkv
        del meta.slot_mapping_scale_fullkv

        meta.prepare_for_draft_forward.side_effect = (
            lambda: DSAtrtllmAttentionMetadata.prepare_for_draft_forward(meta)
        )
        meta.restore_after_draft_forward.side_effect = (
            lambda saved_state: DSAtrtllmAttentionMetadata.restore_after_draft_forward(
                meta, saved_state
            )
        )

        def is_attn_metadata(obj, cls):
            if cls in (TrtllmAttentionMetadata, DSAtrtllmAttentionMetadata):
                return obj is meta
            return builtins.isinstance(obj, cls)

        with (
            patch(
                "tensorrt_llm._torch.speculative.interface.isinstance",
                side_effect=is_attn_metadata,
            ),
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.torch.cuda.is_current_stream_capturing",
                return_value=True,
            ),
        ):
            saved = prepare_attn_metadata_for_draft_replay(meta, mgr)

        assert "saved_backend_state" in saved
        assert meta.slot_mapping_fp8 is draft_buffers["slot_mapping_fp8"]
        restore_attn_metadata_after_draft_replay(meta, saved)
        assert meta.slot_mapping_fp8 is target_buffers["slot_mapping_fp8"]
        assert meta.slot_mapping_fp8_fullkv is target_buffers["slot_mapping_fp8"]

    @staticmethod
    def _make_draft_replay_fixture(device: str):
        """Build a minimal real DSAtrtllmAttentionMetadata + fake draft cache manager."""
        num_seqs = 4
        max_draft_tokens = 3
        repeat_factor = 1 + max_draft_tokens
        num_tokens = num_seqs * repeat_factor
        tokens_per_block = 64
        max_blocks_per_seq = 8
        # Offset each request into a distinct logical block so per-request pages
        # affect every slot-mapping row across the full draft width.
        num_cached_tokens_per_seq = [16 + r * tokens_per_block for r in range(num_seqs)]

        class _FakeDraftManager(DSACacheManager):
            def __init__(self):
                self.kv_connector_manager = None
                self.is_estimating_kv_cache = False
                self.index_head_dim = 128
                self.tokens_per_block = tokens_per_block
                self.max_blocks_per_seq = max_blocks_per_seq
                self.indexer_k_cache_page_scale = 1
                self.use_fp4 = False
                self.host_kv_cache_block_offsets = torch.zeros(
                    (num_seqs, max_blocks_per_seq), dtype=torch.int32
                )
                self.current_pool_indices = torch.zeros(
                    (num_seqs, max_blocks_per_seq), dtype=torch.int32
                )

            def get_pool_block_indices(
                self,
                num_seqs: int,
                *,
                request_ids: list[int] | None = None,
                num_contexts: int = 0,
                beam_width: int = 1,
            ) -> torch.Tensor:
                return self.current_pool_indices[:num_seqs]

        meta = object.__new__(DSAtrtllmAttentionMetadata)
        meta.enable_flash_mla = False
        meta.enable_context_mla_with_cached_kv = False
        meta.enable_helix = False
        meta.indexer_head_dim = 128
        meta.indexer_quant_block_size = 128
        meta._tokens_per_block = tokens_per_block
        meta.compress_ratios = frozenset({1})
        meta._num_contexts = 0
        meta._num_generations = num_seqs
        meta._num_ctx_tokens = 0
        meta._num_tokens = num_tokens
        meta.beam_width = 1
        meta.request_ids = list(range(num_seqs))
        seq_lens = torch.full((num_seqs,), repeat_factor, dtype=torch.int32)
        if device.startswith("cuda"):
            meta.seq_lens = seq_lens
            meta.seq_lens_kv = seq_lens.clone()
        else:
            # Avoid the seq_lens/seq_lens_kv property setters, which call .cuda().
            meta._seq_lens = seq_lens
            meta._seq_lens_kv = seq_lens.clone()
            meta._seq_lens_cuda = None
            meta._seq_lens_kv_cuda = None
            meta.on_update()
        meta.kv_cache_params = SimpleNamespace(
            num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            num_extra_kv_tokens=0,
        )
        meta.use_expanded_buffers_for_mtp = True
        meta.ragged_verify_lens = None
        meta.runtime_tokens_per_gen_step = repeat_factor
        meta.expand_for_dsl = False
        meta.dsl_expand_factor = 1
        meta.max_draft_tokens = max_draft_tokens
        meta.draft_replay_swapped_attrs = {}
        meta._pool_cache_valid = False
        meta._group_remap_batched = {}
        meta._skipped_topk_groups = {}
        meta.nvfp4_mla_context_fp8_scratch = None
        meta.kv_cache_manager = object()
        meta.kv_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.host_kv_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32
        )
        meta.draft_kv_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )

        # Target buffers
        meta.indexer_k_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.host_indexer_k_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32
        )
        meta.slot_mapping_fp8 = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
        meta.host_slot_mapping_fp8 = torch.zeros((num_tokens,), dtype=torch.int64)
        meta.slot_mapping_scale = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
        meta.host_slot_mapping_scale = torch.zeros((num_tokens,), dtype=torch.int64)
        meta.block_table = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.block_table_expanded = torch.zeros(
            (num_tokens, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.host_block_table_expanded = torch.zeros(
            (num_tokens, max_blocks_per_seq), dtype=torch.int32
        )

        # The CUDA fixture pins these three persistent workspaces so that an
        # upload that skips its snapshot reads the rows that Step B writes.
        # CPU fixtures and production allocations stay pageable. Expanded block
        # tables are uploaded directly from freshly built tensors during draft
        # replay (no host_draft_block_table_expanded workspace).
        pin = device.startswith("cuda")
        meta.draft_indexer_k_cache_block_offsets = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.host_draft_indexer_k_cache_block_offsets = torch.full(
            (num_seqs, max_blocks_per_seq), -7, dtype=torch.int32, pin_memory=pin
        )
        meta.draft_slot_mapping_fp8 = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
        meta.host_draft_slot_mapping_fp8 = torch.full(
            (num_tokens,), -7, dtype=torch.int64, pin_memory=pin
        )
        meta.draft_slot_mapping_scale = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
        meta.host_draft_slot_mapping_scale = torch.full(
            (num_tokens,), -7, dtype=torch.int64, pin_memory=pin
        )
        meta.draft_block_table = torch.zeros(
            (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
        )
        meta.draft_block_table_expanded = torch.zeros(
            (num_tokens, max_blocks_per_seq), dtype=torch.int32, device=device
        )

        draft_mgr = _FakeDraftManager()
        blocks_a = torch.tensor(
            [[10 + r * 16 + c for c in range(max_blocks_per_seq)] for r in range(num_seqs)],
            dtype=torch.int32,
        )
        blocks_b = torch.tensor(
            [[200 + r * 16 + c for c in range(max_blocks_per_seq)] for r in range(num_seqs)],
            dtype=torch.int32,
        )
        return meta, draft_mgr, blocks_a, blocks_b

    @staticmethod
    def _expected_draft_replay_buffers(
        blocks: torch.Tensor,
        num_cached_tokens_per_seq: list[int],
        repeat_factor: int,
        *,
        tokens_per_block: int = 64,
        head_dim: int = 128,
        quant_block_size: int = 128,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute expected draft replay outputs independently of the code under test."""
        num_seqs = blocks.shape[0]
        expanded = blocks.repeat_interleave(repeat_factor, dim=0)
        scale_size = head_dim // quant_block_size * 4
        block_stride = tokens_per_block * (head_dim + scale_size)
        scale_base_offset = tokens_per_block * head_dim
        fp8_rows: list[int] = []
        scale_rows: list[int] = []
        for req_idx in range(num_seqs):
            base = num_cached_tokens_per_seq[req_idx]
            for off in range(repeat_factor):
                pos = base + off
                blk_id = int(blocks[req_idx, pos // tokens_per_block].item())
                pos_in_blk = pos % tokens_per_block
                fp8_rows.append(blk_id * block_stride + pos_in_blk * head_dim)
                scale_rows.append(
                    blk_id * block_stride + scale_base_offset + pos_in_blk * scale_size
                )
        return (
            blocks.to(device=device),
            expanded.to(device=device),
            torch.tensor(fp8_rows, dtype=torch.int64, device=device),
            torch.tensor(scale_rows, dtype=torch.int64, device=device),
        )

    def test_non_capture_draft_replay_uses_device_copy_snapshots(self):
        """Outside capture, draft replay uploads through device_copy.copy(..., snapshot=snapshot_host)
        and passes indexer_params to gather setup."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import DSACopySite, Indexer
        from tensorrt_llm._torch.pyexecutor import device_copy

        meta, draft_mgr, blocks_a, blocks_b = self._make_draft_replay_fixture("cpu")
        target_host_offsets = meta.host_indexer_k_cache_block_offsets
        target_host_expanded = meta.host_block_table_expanded
        target_host_fp8 = meta.host_slot_mapping_fp8
        target_host_scale = meta.host_slot_mapping_scale
        draft_host_offsets = meta.host_draft_indexer_k_cache_block_offsets
        draft_host_fp8 = meta.host_draft_slot_mapping_fp8
        draft_host_scale = meta.host_draft_slot_mapping_scale

        calls: list[tuple[DSACopySite, object, torch.Tensor, object]] = []
        orig_snapshot = device_copy.snapshot_host
        orig_copy = device_copy.copy
        orig_gather = Indexer.recompute_context_kv_gather_mappings
        gather_params: list[object] = []

        def recording_copy(site, dst, src, *, unchanged=False, on_drop=None, snapshot=None):
            assert snapshot is orig_snapshot
            assert unchanged is False
            snap = snapshot(src)
            calls.append((site, src, snap, snapshot))
            return orig_copy(site, dst, snap, unchanged=unchanged, on_drop=on_drop, snapshot=None)

        def recording_gather(m, indexer_params=None):
            gather_params.append(indexer_params)
            return orig_gather(m, indexer_params=indexer_params)

        with (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.torch.cuda.is_current_stream_capturing",
                return_value=False,
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.device_copy.copy",
                side_effect=recording_copy,
            ),
            patch.object(
                Indexer,
                "recompute_context_kv_gather_mappings",
                side_effect=recording_gather,
            ),
        ):
            draft_mgr.current_pool_indices = blocks_a
            saved_a = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
            assert meta.host_indexer_k_cache_block_offsets is draft_host_offsets
            assert meta.host_block_table_expanded is target_host_expanded
            assert meta.host_slot_mapping_fp8 is draft_host_fp8
            assert meta.host_slot_mapping_scale is draft_host_scale
            assert getattr(meta, "_snapshot_draft_host_copies", False) is False
            calls_a = {site: (src, snap) for site, src, snap, _ in calls}
            calls.clear()
            restore_attn_metadata_after_draft_replay(meta, saved_a)

            draft_mgr.current_pool_indices = blocks_b
            saved_b = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
            assert getattr(meta, "_snapshot_draft_host_copies", False) is False
            calls_b = {site: (src, snap) for site, src, snap, _ in calls}
            restore_attn_metadata_after_draft_replay(meta, saved_b)

        expected_sites = {
            DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS,
            DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE,
            DSACopySite.DRAFT_SLOT_MAPPING_FP8,
            DSACopySite.DRAFT_SLOT_MAPPING_SCALE,
        }
        assert set(calls_a) == expected_sites
        assert set(calls_b) == expected_sites
        assert len(gather_params) == 2 and all(p is not None for p in gather_params)

        exp_a = self._expected_draft_replay_buffers(
            blocks_a, meta.kv_cache_params.num_cached_tokens_per_seq, 4
        )
        exp_b = self._expected_draft_replay_buffers(
            blocks_b, meta.kv_cache_params.num_cached_tokens_per_seq, 4
        )
        site_order = (
            DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS,
            DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE,
            DSACopySite.DRAFT_SLOT_MAPPING_FP8,
            DSACopySite.DRAFT_SLOT_MAPPING_SCALE,
        )
        for site, want_a, want_b in zip(site_order, exp_a, exp_b):
            src_a, snap_a = calls_a[site]
            src_b, snap_b = calls_b[site]
            if site is DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE:
                # Expanded block tables are uploaded directly from freshly built
                # tensors without staging through target_host_expanded.
                assert src_a is not target_host_expanded
                assert src_b is not target_host_expanded
            else:
                # Same persistent host workspace is reused across steps, while each
                # snapshot keeps its own step's bytes intact.
                assert src_a.data_ptr() == src_b.data_ptr()
            assert snap_a is not snap_b
            assert torch.equal(snap_a, want_a)
            assert torch.equal(snap_b, want_b)

        assert meta.host_indexer_k_cache_block_offsets is target_host_offsets
        assert meta.host_block_table_expanded is target_host_expanded
        assert torch.equal(target_host_expanded, torch.zeros_like(target_host_expanded))
        assert meta.host_slot_mapping_fp8 is target_host_fp8
        assert meta.host_slot_mapping_scale is target_host_scale

    def test_non_capture_draft_replay_dsl_and_helix_disjoint_rows(self):
        """Draft replay snapshots cover DSL expansion and disjoint Helix host slot rows."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import DSACopySite
        from tensorrt_llm._torch.pyexecutor import device_copy

        meta, draft_mgr, blocks_a, blocks_b = self._make_draft_replay_fixture("cpu")
        meta.use_expanded_buffers_for_mtp = False
        meta.expand_for_dsl = True
        meta.dsl_expand_factor = 2
        meta.enable_helix = True
        meta.helix_is_inactive_rank_cpu = torch.zeros((meta.num_seqs,), dtype=torch.bool)
        # Expand host/device slot buffers past the compact 16-row span so the
        # disjoint slice [18:20] can be rewritten and uploaded separately.
        meta.draft_slot_mapping_fp8 = torch.zeros((24,), dtype=torch.int64)
        meta.host_draft_slot_mapping_fp8 = torch.full((24,), -7, dtype=torch.int64)
        meta.draft_slot_mapping_scale = torch.zeros((24,), dtype=torch.int64)
        meta.host_draft_slot_mapping_scale = torch.full((24,), -7, dtype=torch.int64)
        step_tag = [1000]

        def _rewrite_disjoint(_params):
            tag = step_tag[0]
            meta.host_slot_mapping_fp8[18:20] = torch.tensor([tag, tag + 1], dtype=torch.int64)
            meta.host_slot_mapping_scale[18:20] = torch.tensor(
                [tag // 10, tag // 10 + 1], dtype=torch.int64
            )
            return slice(18, 20)

        meta.helix_host_gen_slot_rows = _rewrite_disjoint

        snapshots: list[tuple[DSACopySite, torch.Tensor]] = []
        orig_copy = device_copy.copy

        def recording_copy(site, dst, src, *, unchanged=False, on_drop=None, snapshot=None):
            assert snapshot is device_copy.snapshot_host
            snap = snapshot(src)
            snapshots.append((site, snap))
            return orig_copy(site, dst, snap, unchanged=unchanged, on_drop=on_drop, snapshot=None)

        with (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.torch.cuda.is_current_stream_capturing",
                return_value=False,
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.device_copy.copy",
                side_effect=recording_copy,
            ),
        ):
            draft_mgr.current_pool_indices = blocks_a
            saved_a = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
            snaps_a = list(snapshots)
            snapshots.clear()
            restore_attn_metadata_after_draft_replay(meta, saved_a)

            step_tag[0] = 2000
            draft_mgr.current_pool_indices = blocks_b
            saved_b = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
            snaps_b = list(snapshots)
            restore_attn_metadata_after_draft_replay(meta, saved_b)

        dsl_a = [s for site, s in snaps_a if site is DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE]
        dsl_b = [s for site, s in snaps_b if site is DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE]
        assert len(dsl_a) == 1 and len(dsl_b) == 1
        assert torch.equal(dsl_a[0], blocks_a.repeat_interleave(2, dim=0))
        assert torch.equal(dsl_b[0], blocks_b.repeat_interleave(2, dim=0))

        fp8_a = [s for site, s in snaps_a if site is DSACopySite.DRAFT_SLOT_MAPPING_FP8]
        fp8_b = [s for site, s in snaps_b if site is DSACopySite.DRAFT_SLOT_MAPPING_FP8]
        scale_a = [s for site, s in snaps_a if site is DSACopySite.DRAFT_SLOT_MAPPING_SCALE]
        scale_b = [s for site, s in snaps_b if site is DSACopySite.DRAFT_SLOT_MAPPING_SCALE]
        assert len(fp8_a) == 2 and len(fp8_b) == 2
        assert fp8_a[1].tolist() == [1000, 1001]
        assert fp8_b[1].tolist() == [2000, 2001]
        assert scale_a[1].tolist() == [100, 101]
        assert scale_b[1].tolist() == [200, 201]
        assert meta.draft_slot_mapping_fp8[18:20].tolist() == [2000, 2001]
        assert meta.draft_slot_mapping_scale[18:20].tolist() == [200, 201]

    @pytest.mark.parametrize(
        ("enable_cached_ctx_mla", "enable_flash_mla"),
        [(False, False), (True, False), (False, True)],
    )
    def test_draft_replay_failure_rolls_back_all_swaps(
        self, enable_cached_ctx_mla: bool, enable_flash_mla: bool
    ):
        """A staging failure inside prepare_for_draft_forward must restore the caller's
        draft-manager swaps and all DSA bindings, invalidate FlashMLA metadata when
        enabled, and leave the metadata reusable."""
        from tensorrt_llm._torch.pyexecutor import device_copy

        meta, draft_mgr, blocks_a, blocks_b = self._make_draft_replay_fixture("cpu")
        meta.enable_context_mla_with_cached_kv = enable_cached_ctx_mla
        meta.enable_flash_mla = enable_flash_mla
        if enable_cached_ctx_mla:
            meta.slot_mapping_fp8_fullkv = torch.zeros((4,), dtype=torch.int64)
            meta.slot_mapping_scale_fullkv = torch.zeros((4,), dtype=torch.int64)
        else:
            meta.slot_mapping_fp8_fullkv = meta.slot_mapping_fp8
            meta.slot_mapping_scale_fullkv = meta.slot_mapping_scale

        ref_names = [
            "kv_cache_manager",
            "kv_cache_block_offsets",
            "host_kv_cache_block_offsets",
            "host_indexer_k_cache_block_offsets",
            "indexer_k_cache_block_offsets",
            "host_slot_mapping_fp8",
            "slot_mapping_fp8",
            "host_slot_mapping_scale",
            "slot_mapping_scale",
            "block_table",
            "block_table_expanded",
            "host_block_table_expanded",
            "slot_mapping_fp8_fullkv",
            "slot_mapping_scale_fullkv",
        ]
        if enable_flash_mla:
            meta.block_ids_per_seq = torch.full((4, 8), 11, dtype=torch.int32)
            meta.kv_block_ids_per_seq = torch.full((4, 8), 12, dtype=torch.int32)
            meta.draft_block_ids_per_seq = torch.full((4, 8), 21, dtype=torch.int32)
            meta.draft_kv_block_ids_per_seq = torch.full((4, 8), 22, dtype=torch.int32)
            meta._flash_mla_metadata_valid = True
            # Stub prepare_flash_mla so the fixture avoids CUDA copies and enters
            # prepare_for_draft_forward with _flash_mla_metadata_valid still True.
            meta.prepare_flash_mla = lambda: None
            ref_names.extend(("block_ids_per_seq", "kv_block_ids_per_seq"))

        target_manager = meta.kv_cache_manager
        target_refs = {name: getattr(meta, name) for name in ref_names}
        meta._pool_cache_valid = True
        orig_snapshot = device_copy.snapshot_host
        call_count = [0]

        def fail_on_second_snapshot(src):
            call_count[0] += 1
            if call_count[0] == 2:
                raise RuntimeError("injected pinned staging failure")
            return orig_snapshot(src)

        with (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.torch.cuda.is_current_stream_capturing",
                return_value=False,
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.device_copy.snapshot_host",
                side_effect=fail_on_second_snapshot,
            ),
        ):
            draft_mgr.current_pool_indices = blocks_a
            with pytest.raises(RuntimeError, match="injected pinned staging failure"):
                prepare_attn_metadata_for_draft_replay(meta, draft_mgr)

        assert meta.draft_replay_swapped_attrs == {}
        assert meta._pool_cache_valid is False
        if enable_flash_mla:
            assert meta._flash_mla_metadata_valid is False
        assert getattr(meta, "_snapshot_draft_host_copies", False) is False
        assert meta.kv_cache_manager is target_manager
        for name, expected in target_refs.items():
            assert getattr(meta, name) is expected, f"{name} was not restored on failure"

        # A second draft batch must prepare and restore cleanly on the same metadata.
        with patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.torch.cuda.is_current_stream_capturing",
            return_value=False,
        ):
            draft_mgr.current_pool_indices = blocks_b
            saved_b = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
            assert meta.kv_cache_manager is draft_mgr
            restore_attn_metadata_after_draft_replay(meta, saved_b)

        assert meta.draft_replay_swapped_attrs == {}
        assert meta.kv_cache_manager is target_manager


def test_production_draft_host_workspaces_are_pageable():
    """Production create_buffers_for_indexer/create_expanded_buffers allocate the three
    persistent host_draft_* workspaces as pageable CPU tensors and omit the retired
    host_draft_block_table_expanded buffer."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAMetadataParams
    from tensorrt_llm._utils import prefer_pinned

    if not prefer_pinned():
        pytest.skip("prefer_pinned() is False on this host")

    meta = object.__new__(DSAtrtllmAttentionMetadata)
    meta.sparse_metadata_params = DSAMetadataParams(
        indexer_max_chunk_size=64,
        max_sparse_topk=4,
        index_head_dim=128,
        enable_indexer_skip=False,
        enable_heuristic_topk=False,
        use_cute_dsl_topk=False,
        use_cute_dsl_paged_mqa_logits=False,
        q_split_threshold=1,
    )
    meta.max_num_sequences = 2
    meta.max_num_tokens = 8
    meta.num_sparse_topk = 4
    meta.max_draft_tokens = 3
    meta._draft_alloc_cap = 3
    meta._radix_rows_per_sequence = 1
    meta.num_sms = 1
    meta.cuda_graph_buffers = None
    meta.kv_cache_manager = SimpleNamespace(max_blocks_per_seq=4)
    draft_mgr = SimpleNamespace(max_blocks_per_seq=4)
    meta.draft_kv_cache_manager = draft_mgr
    meta.enable_context_mla_with_cached_kv = False
    meta.use_fp8_ds_mla = False
    meta.enable_indexer_skip = False
    meta.needs_gvr_prior = False
    meta.enable_ragged_verification = False
    meta.get_empty = Mock(
        side_effect=lambda _, shape, **kwargs: torch.empty(tuple(shape), dtype=kwargs["dtype"])
    )

    with patch(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.is_dsa_cache_manager",
        side_effect=lambda mgr: mgr is draft_mgr,
    ):
        meta.create_buffers_for_indexer(capture_graph=False)

    assert not hasattr(meta, "host_draft_block_table_expanded")
    draft_host_bufs = (
        meta.host_draft_indexer_k_cache_block_offsets,
        meta.host_draft_slot_mapping_fp8,
        meta.host_draft_slot_mapping_scale,
    )
    for buf in draft_host_bufs:
        assert not buf.is_pinned()

    # Positive control: on pinning hosts, the target host buffers are pinned
    # while persistent draft workspaces stay pageable.
    for buf in (
        meta.host_indexer_k_cache_block_offsets,
        meta.host_slot_mapping_fp8,
        meta.host_slot_mapping_scale,
        meta.host_block_table_expanded,
    ):
        assert buf.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(
    bool(int(os.environ.get("CUDA_LAUNCH_BLOCKING", 0))),
    reason="CUDA_LAUNCH_BLOCKING=1 serializes Step A and defeats the overlap gate",
)
def test_dsa_draft_replay_no_pinned_overwrite_under_overlap_backlog():
    """Regression for #24548: async H2D copies from Step A draft replay must not be
    corrupted when Step B overwrites persistent host_draft_* buffers while Step A is pending."""
    meta, draft_mgr, blocks_a, blocks_b = (
        TestPrepareRestoreAttnMetadataForDraftReplay._make_draft_replay_fixture("cuda")
    )
    expected_a = TestPrepareRestoreAttnMetadataForDraftReplay._expected_draft_replay_buffers(
        blocks_a, meta.kv_cache_params.num_cached_tokens_per_seq, 4, device="cuda"
    )
    expected_b = TestPrepareRestoreAttnMetadataForDraftReplay._expected_draft_replay_buffers(
        blocks_b, meta.kv_cache_params.num_cached_tokens_per_seq, 4, device="cuda"
    )
    for buf_idx, (exp_a, exp_b) in enumerate(zip(expected_a, expected_b)):
        assert not torch.equal(exp_a, exp_b), f"buffer {buf_idx} must differ between Step A and B"

    # Warm PyTorch's CachingHostAllocator once so cold cudaHostAlloc does not
    # implicitly drain the stream gate, then zero draft device buffers so an
    # omitted upload cannot pass by reading leftover warmup data.
    for warm_blocks in (blocks_a, blocks_b):
        draft_mgr.current_pool_indices = warm_blocks
        warm_saved = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
        restore_attn_metadata_after_draft_replay(meta, warm_saved)
    torch.cuda.synchronize()
    for dst_buf in (
        meta.draft_indexer_k_cache_block_offsets,
        meta.draft_block_table_expanded,
        meta.draft_slot_mapping_fp8,
        meta.draft_slot_mapping_scale,
    ):
        dst_buf.zero_()
    torch.cuda.synchronize()

    prepare_inputs_event = torch.cuda.Event()
    gate_done = torch.cuda.Event()
    step_a_h2d_done = torch.cuda.Event()
    sleep_ctl = DeviceSleepCtl()
    saved_a = None
    saved_b = None
    try:
        # Mirror runner.py recording _prepare_inputs_event BEFORE draft replay.
        prepare_inputs_event.record()
        device_sleep(10.0, ctl=sleep_ctl, spin_s=0.01)
        gate_done.record()

        draft_mgr.current_pool_indices = blocks_a
        saved_a = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
        step_a_h2d_done.record()
        snap_a = (
            meta.draft_indexer_k_cache_block_offsets[:4, :8].clone(),
            meta.draft_block_table_expanded[:16, :8].clone(),
            meta.draft_slot_mapping_fp8[:16].clone(),
            meta.draft_slot_mapping_scale[:16].clone(),
        )
        restore_attn_metadata_after_draft_replay(meta, saved_a)
        saved_a = None

        # Mirror _wait_for_model_engine_input_copy() waiting only on the early event.
        prepare_inputs_event.synchronize()

        draft_mgr.current_pool_indices = blocks_b
        saved_b = prepare_attn_metadata_for_draft_replay(meta, draft_mgr)
        # Prove the gate and Step A's queued H2D copies were still pending when Step B ran.
        assert not gate_done.query(), "stream gate finished before Step B prepared metadata"
        assert not step_a_h2d_done.query(), "Step A H2D completed before Step B prepared metadata"
        snap_b = (
            meta.draft_indexer_k_cache_block_offsets[:4, :8].clone(),
            meta.draft_block_table_expanded[:16, :8].clone(),
            meta.draft_slot_mapping_fp8[:16].clone(),
            meta.draft_slot_mapping_scale[:16].clone(),
        )
        restore_attn_metadata_after_draft_replay(meta, saved_b)
        saved_b = None
    finally:
        sleep_ctl.cancel()
        if saved_b is not None:
            restore_attn_metadata_after_draft_replay(meta, saved_b)
        if saved_a is not None:
            restore_attn_metadata_after_draft_replay(meta, saved_a)
        torch.cuda.synchronize()

    for buf_idx, (got_a, exp_a, got_b, exp_b) in enumerate(
        zip(snap_a, expected_a, snap_b, expected_b)
    ):
        assert torch.equal(got_a, exp_a), (
            f"buffer {buf_idx} corrupted: got {got_a.tolist()} != {exp_a.tolist()}"
        )
        assert torch.equal(got_b, exp_b), (
            f"buffer {buf_idx} Step B mismatch: got {got_b.tolist()} != {exp_b.tolist()}"
        )


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_blackwell
def test_cutedsl_mqa_logits_output_buffer_persistent(dsa_cache_manager):
    """Regression: the CuteDSL paged-MQA-logits output must have a STABLE address
    across calls, not be a per-forward ``torch.empty``.

    At long context the ``[B*next_n, kv_len]`` output is large; as a churning
    transient it goes stale under CUDA-graph replay when another subsystem
    co-captured in the same graph (e.g. the MTP / one-model spec sampler)
    perturbs the shared pool. It must instead be drawn from the reserved
    ``get_memory_buffers`` arena (like the CuteDSL topk runner), so its address is
    identical across calls.

    Fails before the fix (two distinct ``torch.empty`` addresses while the first
    output is kept alive); passes after (same reserved-arena address).
    """
    from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

    batch_size, next_n = 4, 1
    head_dim, block_size, index_topk = 128, 64, 2048
    heads = 32
    kv_len = 4096

    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=kv_len,
        num_layers=1,
        index_topk=index_topk,
    )
    create_indexer(sparse_attn_config, layer_idx=0)

    request_ids = list(range(batch_size))
    kv_lens = torch.full((batch_size,), kv_len, dtype=torch.int32)
    cache_manager.add_dummy_requests(
        request_ids=request_ids, token_nums=kv_lens.tolist(), is_gen=False
    )

    metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=0,
        num_generations=batch_size,
        seq_lens=torch.full((batch_size,), next_n, dtype=torch.int32),
        kv_lens=kv_lens.clone(),
        num_cached_tokens=[kv_len - next_n] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=0,
        num_tokens=batch_size * next_n,
        max_draft_tokens=next_n - 1,
        index_topk=index_topk,
        use_cute_dsl_paged_mqa_logits=True,
    )
    Indexer.prepare(metadata)

    kv_cache = cache_manager.get_indexer_k_cache_buffers(0)
    q = torch.randn((batch_size, next_n, heads, head_dim), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((batch_size * next_n, heads), device="cuda", dtype=torch.float32)
    context_lens = metadata.gen_indexer_kv_lens_cuda_runtime
    block_table = metadata.indexer_k_cache_block_offsets[0:batch_size]
    sched = metadata.scheduler_metadata_buffer

    def _mqa():
        return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
            q, kv_cache, weights, context_lens, block_table, sched, kv_len
        )

    out1 = _mqa()
    ptr1 = out1.data_ptr()
    out2 = _mqa()  # out1 kept alive: a fresh torch.empty would land elsewhere
    ptr2 = out2.data_ptr()

    assert ptr1 == ptr2, (
        f"CuteDSL mqa-logits output address changed across calls "
        f"({ptr1:#x} -> {ptr2:#x}); it must be a persistent reserved-arena buffer "
        f"to avoid stale-pointer IMA under CUDA-graph replay"
    )
    assert "cute_dsl_mqa_logits" in get_memory_buffers().buffers, (
        "CuteDSL mqa-logits output must be drawn from the get_memory_buffers arena"
    )


@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGEMM not available")
@skip_pre_hopper
def test_topk_indices_buffer_cuda_graph(dsa_cache_manager):
    from tensorrt_llm._torch.memory_buffer_utils import Buffers

    batch_size, next_n = 4, 3
    head_dim, block_size = 128, 64
    index_topk = 2048
    kv_len = 512
    layer_idx = 0
    num_tokens = batch_size * next_n

    cache_manager, sparse_attn_config = dsa_cache_manager(
        batch_size=batch_size,
        head_dim=head_dim,
        tokens_per_block=block_size,
        max_seq_len=kv_len,
        num_layers=1,
        index_topk=index_topk,
    )
    indexer = create_indexer(sparse_attn_config, layer_idx=layer_idx)

    request_ids = list(range(batch_size))
    kv_lens = torch.tensor([kv_len] * batch_size, dtype=torch.int32)
    cache_manager.add_dummy_requests(
        request_ids=request_ids,
        token_nums=kv_lens.tolist(),
        is_gen=False,
    )

    metadata = _create_mock_metadata(
        request_ids,
        batch_size,
        num_contexts=0,
        num_generations=batch_size,
        seq_lens=torch.tensor([next_n] * batch_size, dtype=torch.int32),
        kv_lens=kv_lens.clone(),
        num_cached_tokens=[kv_len - next_n] * batch_size,
        cache_manager=cache_manager,
        num_ctx_tokens=0,
        num_tokens=num_tokens,
        max_draft_tokens=next_n - 1,
        index_topk=index_topk,
        enable_indexer_skip=True,
    )
    assert metadata.skip_indexer_for_gen_reqs, (
        "test setup must hit the skip-indexer path (kv_len <= index_topk)"
    )

    metadata.is_cuda_graph = True
    metadata.cuda_graph_buffers = Buffers()

    hidden_states = torch.zeros((num_tokens, 1), device="cuda", dtype=torch.bfloat16)
    dummy = torch.zeros((num_tokens, 1), device="cuda", dtype=torch.bfloat16)

    def _run_indexer():
        return indexer.sparse_attn_indexer(
            metadata,
            hidden_states,
            q_fp8=dummy,
            k_fp8=dummy,
            k_scale=dummy,
            weights=dummy,
        )

    out1 = _run_indexer()
    ptr1 = out1.data_ptr()
    out2 = _run_indexer()
    ptr2 = out2.data_ptr()

    assert ptr1 == ptr2, (
        f"indexer topk-output buffer address changed across calls "
        f"({ptr1:#x} -> {ptr2:#x}); under CUDA-graph capture it must be a "
        f"persistent reserved-arena buffer to avoid stale-pointer IMA"
    )
    assert "indexer_topk_out_buffer" in metadata.cuda_graph_buffers.buffers, (
        "indexer topk-output buffer must be drawn from the cuda_graph_buffers arena"
    )


# --- The subclass seams of Indexer.sparse_attn_indexer ----------------------------------------


def _seam_indexer():
    indexer = Indexer.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    return indexer


@pytest.mark.cpu_only
def test_reused_topk_copy_is_the_row_copy():
    gen = torch.Generator().manual_seed(0)
    shared = torch.randint(0, 1000, (4, 16), generator=gen, dtype=torch.int32)
    buffer = torch.full((12, 16), -1, dtype=torch.int32)
    expected = buffer.clone()
    expected[2:5, :] = shared[:3, :]

    _seam_indexer()._copy_reused_topk(
        SimpleNamespace(shared_topk_indices=shared), buffer, 2, 3, 3, False, None
    )

    assert torch.equal(buffer, expected)


@pytest.mark.cpu_only
def test_fill_decode_topk_leaves_the_rows_to_the_decode_branch():
    buffer = torch.full((6, 8), -1, dtype=torch.int32)

    filled = _seam_indexer()._fill_decode_topk(SimpleNamespace(), None, None, buffer, 0, 6)

    assert filled is False
    assert bool((buffer == -1).all())


def _stored_rows_inline(
    indexer,
    topk_indices_buffer,
    metadata,
    num_contexts,
    num_generations,
    num_gen_tokens,
    token_offset,
    has_prefill,
    has_decode,
    is_generation,
):
    """The statements ``sparse_attn_indexer`` ran in place of ``_store_mtp_shared_rows``."""
    rows = None
    if has_decode:
        next_n = num_gen_tokens // num_generations
        gen_topk = topk_indices_buffer[token_offset : token_offset + num_gen_tokens]
        rows = indexer._mtp_last_accepted_rows(
            gen_topk, metadata, num_contexts, num_generations, next_n
        )
    if has_prefill:
        ctx_last = torch.cumsum(metadata.seq_lens_cuda[:num_contexts].to(torch.long), dim=0) - 1
        ctx_rows = topk_indices_buffer[ctx_last]
        rows = ctx_rows if rows is None else torch.cat([ctx_rows, rows])
    if rows is not None:
        shared_topk_indices = metadata.shared_topk_indices
        if shared_topk_indices is None:
            metadata.shared_topk_indices = rows.contiguous()
        else:
            row_start = num_contexts if is_generation else 0
            shared_topk_indices[row_start : row_start + rows.shape[0], : rows.shape[1]].copy_(rows)


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_prefill, has_decode", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("is_generation", [True, False])
@pytest.mark.parametrize("preset", [False, True], ids=["unset", "preset"])
@pytest.mark.parametrize("accepted", [None, (0, 0, 1, 4, 2)], ids=["no_counts", "counts"])
def test_mtp_shared_rows_are_the_inline_statements(
    has_prefill, has_decode, is_generation, preset, accepted
):
    num_contexts, num_generations, next_n = 2, 3, 4
    seq_lens = torch.tensor([5, 3] + [next_n] * num_generations, dtype=torch.int32)
    token_offset = int(seq_lens[:num_contexts].sum())
    num_gen_tokens = num_generations * next_n
    gen = torch.Generator().manual_seed(1)
    buffer = torch.randint(
        0, 1000, (token_offset + num_gen_tokens, 6), generator=gen, dtype=torch.int32
    )

    def metadata():
        return SimpleNamespace(
            seq_lens_cuda=seq_lens.clone(),
            mtp_num_accepted=None if accepted is None else torch.tensor(accepted),
            shared_topk_indices=(torch.full((8, 8), -7, dtype=torch.int32) if preset else None),
        )

    args = (num_contexts, num_generations, num_gen_tokens, token_offset)
    flags = (has_prefill, has_decode, is_generation)
    expected, got = metadata(), metadata()
    indexer = _seam_indexer()
    _stored_rows_inline(indexer, buffer.clone(), expected, *args, *flags)
    seam_buffer = buffer.clone()
    indexer._store_mtp_shared_rows(seam_buffer, got, *args, *flags)

    assert torch.equal(seam_buffer, buffer)
    assert torch.equal(got.shared_topk_indices, expected.shared_topk_indices)


@pytest.mark.cpu_only
def test_dsa_metadata_active_width_ratio_slot_mapping_and_dsl_block_table_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify active gen width, ratio-4 slot preservation vs ratio-1 write, and DSL row expansion."""
    from tensorrt_llm._torch.attention.metadata.base import Metadata, _Registry
    from tensorrt_llm._torch.attention.metadata.dsa import DSAMetadata

    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.dsa.indexer.use_cute_dsl_paged_mqa_logits",
        lambda requested: requested,
    )
    meta = DSAMetadata.__new__(DSAMetadata)
    Metadata.__init__(meta, _Registry(), SimpleNamespace())
    meta.max_draft_tokens = 3
    meta.has_indexer = True
    meta.sparse_metadata_params = SimpleNamespace(use_cute_dsl_paged_mqa_logits=True)
    meta._tokens_per_block = 64
    meta._group_remap_batched = {}
    meta._cached_pool_view = None
    meta._pool_view_cache_valid = False
    meta.indexer_quant_block_size = 128
    meta.use_fp8_ds_mla = False
    meta.skip_indexer_for_ctx_reqs = False
    meta.skip_indexer_for_gen_reqs = False
    meta.is_cuda_graph = False
    meta.use_fused_decode_metadata = False
    meta.expand_for_dsl = True
    meta.dsl_kernel_atoms = 1
    meta.dsl_expand_factor = 2
    meta.num_sms = 1
    meta.indexer_k_cache_block_offsets = torch.tensor(
        [[10, 11], [20, 21], [30, 31]], dtype=torch.int32
    )
    meta.slot_mapping_fp8 = torch.full((8,), -99, dtype=torch.int64)
    meta.slot_mapping_scale = torch.full((8,), -88, dtype=torch.int64)
    meta.gen_kv_indptr = torch.zeros(4, dtype=torch.int64)
    meta.gen_past_kv_indptr = torch.zeros(4, dtype=torch.int64)
    meta.gen_cached_token_indptr = torch.zeros(4, dtype=torch.int64)
    meta.kv_lens_expanded_cuda = torch.zeros(8, dtype=torch.int32)
    meta.block_table_expanded = torch.zeros((8, 2), dtype=torch.int32)
    meta.scheduler_metadata_buffer = torch.zeros((2, 2), dtype=torch.int32)
    meta.scheduler_metadata_buffer_expanded = torch.zeros_like(meta.scheduler_metadata_buffer)
    meta.req_idx_per_token = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.int32)
    meta.kv_lens_cuda_2d = torch.full((2, 4), -1, dtype=torch.int32)
    meta._compute_kv_lens_row_reorder = lambda: None
    meta.prepare_dense_topk_indices = lambda kv_lens, device=False: None
    meta.ragged_row_kv_lens = lambda num_tokens: None
    meta._invalidate_pool_view_cache = lambda: None

    manager = SimpleNamespace(index_head_dim=128, use_fp4=False)
    # Mixed batch: 1 context (len 3) + 2 generations (active width 2 -> 4 gen tokens).
    core = SimpleNamespace(
        kv_cache_manager=manager,
        num_contexts=1,
        num_generations=2,
        num_seqs=3,
        num_ctx_tokens=3,
        num_tokens=7,
        seq_lens_cuda=torch.tensor([3, 2, 2], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([3, 10, 12], dtype=torch.int32),
    )
    meta._core = core

    # Active width 2 and 1 under max_draft_tokens=3.
    assert meta.gen_token_stride == 2
    assert meta.gen_token_repeat_list() == [2, 2]
    assert meta.update_indexer_kv_lens_2d(core.kv_lens_cuda[1:]).tolist() == [[10, 10], [12, 12]]
    assert meta.kv_lens_cuda_2d.tolist() == [[10, 10, -1, -1], [12, 12, -1, -1]]
    core.num_tokens = 5  # 3 ctx + 2 * 1 gen
    assert meta.gen_token_stride == 1
    assert meta.gen_token_repeat_list() == [1, 1]
    assert meta.update_indexer_kv_lens_2d(core.kv_lens_cuda[1:] + 1).tolist() == [[11], [13]]
    assert meta.kv_lens_cuda_2d.tolist() == [[11, 10, -1, -1], [13, 12, -1, -1]]
    core.num_tokens = 7

    # Ratio-4 preserves staged slot mappings; ratio-1 overwrites them.
    with patch(
        "tensorrt_llm._torch.attention.metadata.dsa.get_paged_mqa_logits_metadata",
        return_value=torch.zeros((2, 2), dtype=torch.int32),
    ):
        meta._indexer_compress_ratio = 4
        meta.derive_from_lengths()
        assert meta.slot_mapping_fp8[:7].tolist() == [-99] * 7
        assert meta.slot_mapping_scale[:7].tolist() == [-88] * 7

        meta._indexer_compress_ratio = 1
        meta.derive_from_lengths()
        # Each block stores 64 FP8 keys of 128 bytes followed by 64 FP32 scales.
        slots = [(10, 0), (10, 1), (10, 2), (20, 8), (20, 9), (30, 10), (30, 11)]
        block_bytes = 64 * (128 + 4)
        assert meta.slot_mapping_fp8[:7].tolist() == [
            block * block_bytes + row * 128 for block, row in slots
        ]
        assert meta.slot_mapping_scale[:7].tolist() == [
            block * block_bytes + 64 * 128 + row * 4 for block, row in slots
        ]

        # Mixed batch + dsl_expand_factor=2 duplicates generation block-table rows.
        expected_bt = torch.tensor([[20, 21], [20, 21], [30, 31], [30, 31]], dtype=torch.int32)
        assert torch.equal(meta.block_table_expanded[:4], expected_bt)
        assert meta.kv_lens_expanded_cuda[:4].tolist() == [10, 10, 12, 12]

        # The next one-token step keeps the split factor but reads the original table.
        core.num_tokens = 5
        core.seq_lens_cuda[1:] = 1
        core.kv_lens_cuda[1:] += 1
        meta.block_table_expanded.fill_(-1)
        meta.scheduler_metadata_buffer_expanded.fill_(-1)
        meta.derive_from_lengths()
        assert (meta.block_table_expanded == -1).all()
        assert meta.kv_lens_expanded_cuda[:4].tolist() == [11, 11, 13, 13]
        assert (meta.scheduler_metadata_buffer_expanded == 0).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    (
        "num_contexts",
        "num_generations",
        "kv_lens",
        "num_extra_kv_tokens",
        "compress_ratio",
        "enable_indexer_skip",
        "expected_ctx",
        "expected_gen",
    ),
    [
        pytest.param(1, 0, [16], 0, 1, True, True, False, id="ctx_at_limit"),
        pytest.param(0, 1, [16], 0, 1, True, False, True, id="gen_at_limit"),
        pytest.param(0, 1, [17], 0, 1, True, False, False, id="gen_over_limit"),
        pytest.param(1, 1, [12, 13], 4, 1, True, True, False, id="mixed_with_extra_kv"),
        pytest.param(1, 1, [8, 8], 0, 4, True, False, False, id="ratio_4_disables_skip"),
        pytest.param(1, 1, [8, 8], 0, 1, False, False, False, id="skip_disabled"),
    ],
)
def test_dsa_metadata_prepare_for_skip_indexer_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    num_contexts: int,
    num_generations: int,
    kv_lens: list[int],
    num_extra_kv_tokens: int,
    compress_ratio: int,
    enable_indexer_skip: bool,
    expected_ctx: bool,
    expected_gen: bool,
) -> None:
    """Check dense top-k allocation and per-phase skipping at the top-k boundary."""
    from tensorrt_llm._torch.attention.metadata.base import Metadata, _Registry
    from tensorrt_llm._torch.attention.metadata.dsa import DSAMetadata

    monkeypatch.setattr("tensorrt_llm._torch.attention.metadata.dsa.prefer_pinned", lambda: False)
    config = SimpleNamespace(max_num_requests=2, max_num_sequences=2, max_num_tokens=2)
    meta = DSAMetadata.__new__(DSAMetadata)
    Metadata.__init__(meta, _Registry(), config)
    meta.get_buffer = lambda shape, dtype, name: torch.zeros(shape, dtype=dtype)
    meta.sparse_metadata_params = SimpleNamespace(has_shared_indexer_layers=False)
    meta.max_draft_tokens = 0
    meta.has_indexer = True
    meta.num_sms = 1
    meta.needs_gvr_prior = False
    meta.enable_indexer_skip = enable_indexer_skip
    meta._indexer_compress_ratio = compress_ratio
    meta.num_sparse_topk = 16
    meta._core = SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_seqs=num_contexts + num_generations,
        kv_cache_params=SimpleNamespace(num_extra_kv_tokens=num_extra_kv_tokens),
    )

    meta._create_buffers(SimpleNamespace(max_blocks_per_seq=1))
    for name in ("topk_indices_buffer", "host_topk_indices_buffer"):
        buffer = getattr(meta, name, None)
        if enable_indexer_skip and compress_ratio == 1:
            assert buffer.shape == (config.max_num_tokens, meta.num_sparse_topk)
        else:
            assert buffer is None

    meta.prepare_for_skip_indexer(torch.tensor(kv_lens, dtype=torch.int32))
    assert meta.skip_indexer_for_ctx_reqs is expected_ctx
    assert meta.skip_indexer_for_gen_reqs is expected_gen


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pool_error,fail_default,retry",
    [
        (torch.OutOfMemoryError("allocation failed"), False, True),
        (RuntimeError("CUDA driver error: out of memory"), False, True),
        (RuntimeError("CUDA out of memory. Tried to allocate 1 GiB"), False, True),
        (RuntimeError("CUDA driver error: invalid argument"), False, False),
        (None, False, False),
        (torch.OutOfMemoryError("allocation failed"), True, True),
        (None, True, False),
    ],
)
def test_compressed_prefill_retries_pool_oom_on_default_allocator(
    monkeypatch, pool_error, fail_default, retry
):
    pool, scope = Mock(), MagicMock()
    pools = {0: pool}
    device = torch.device("cuda:0")
    capturing = pool_error is None
    use_pool = Mock(return_value=scope)
    logits = torch.ones((1, 8))
    default_error = torch.OutOfMemoryError("default allocator failed") if fail_default else None

    def run():
        if scope.__enter__.called and not scope.__exit__.called:
            raise pool_error
        if default_error is not None:
            raise default_error
        return logits

    monkeypatch.setattr(dsa_indexer, "_MQA_LOGITS_POOLS", pools)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_pool)
    compute = Mock(side_effect=run)
    expected_error = pool_error if not retry and not capturing else default_error
    if expected_error is None:
        assert dsa_indexer._run_mqa_logits(device, 8, compute) is logits
    else:
        with pytest.raises(type(expected_error)) as raised:
            dsa_indexer._run_mqa_logits(device, 8, compute)
        assert raised.value is expected_error
    assert compute.call_count == 1 + retry
    assert pools == ({} if retry else {0: pool})
    assert use_pool.call_args_list == ([] if capturing else [call(pool, device=device)])


@pytest.mark.cpu_only
@pytest.mark.parametrize("cached", [0, 5])
def test_helix_context_index_keys_refuse_cached_tokens(cached):
    """Under Helix the context rows read this pass's keys, so cached tokens are refused. With compress_ratio 1 the
    pass's key count equals its token count even with cached tokens, so the check reads the cached count itself."""
    num_ctx_tokens = 6
    metadata = SimpleNamespace(
        enable_helix=True,
        mapping=SimpleNamespace(cp_size=2),
        num_ctx_kv_tokens=num_ctx_tokens,
        num_ctx_cached_tokens=cached,
    )
    # Two generation tokens follow the context tokens.
    k_fp8, k_scale = torch.arange(8), torch.arange(8) * 10
    if cached:
        with pytest.raises(NotImplementedError, match="cached tokens"):
            dsa_indexer._helix_context_index_keys(metadata, k_fp8, k_scale, num_ctx_tokens)
        return
    keys, scales = dsa_indexer._helix_context_index_keys(metadata, k_fp8, k_scale, num_ctx_tokens)
    assert keys.tolist() == list(range(num_ctx_tokens))
    assert scales.tolist() == [10 * i for i in range(num_ctx_tokens)]
