# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical backing, absolute addressing and graph lifetime of the model-owned NoPE table."""

import gc
import weakref

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import identity_rope
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
    DepMLAAttention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import K31DSAParams
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.functional import PositionEmbeddingType

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 NVFP4 DEP identity rotation",
)


def _layer(cls, positions):
    rope = RopeParams(
        dim=64, max_positions=positions, original_max_positions=positions, duplicate_data=True
    )
    return cls(
        "TRTLLM",
        3,
        128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        hidden_size=7168,
        predicted_tokens_per_seq=6,
        q_scaling=1.0,
        pos_embd_params=PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gpt_neox, rope=rope
        ),
        quant_config=None,
        sparse_params=K31DSAParams(is_full_indexer_layer=False),
        dtype=torch.bfloat16,
        aux_stream=None,
        kv_cache_dtype="fp8",
        perf=True,
    )


def _capture_positions(layer):
    table = layer.rotary_cos_sin
    owner = getattr(table, "_k31_identity_mapping", None)
    if owner is None:
        pytest.skip("CUDA VMM unavailable on this device")
    boundary = owner.page_bytes // table.element_size()
    assert boundary < table.numel() and table.is_contiguous()
    indices = torch.tensor(
        [0, 1, boundary - 1, boundary, table.numel() - 2, table.numel() - 1], device=table.device
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = table.reshape(-1).index_select(0, indices)
    # The caller retains the graph's dynamic indices. The model alone owns the table being read.
    return graph, result, indices, weakref.ref(owner)


def test_graph_survives_growth_and_layer_replacement():
    positions = 131072
    attrs = {}
    with model_extra_attrs(attrs):
        old = _layer(DepMLAAttention, positions)
        sibling = _layer(DepMLAAttention, positions)
        assert old.rotary_cos_sin.data_ptr() == sibling.rotary_cos_sin.data_ptr()
        graph, result, indices, original_mapping = _capture_positions(old)
        sibling.rope_params = old.rope_params
        old.ensure_rope_table_size(positions + 14)
        assert sibling.rope_params.max_positions == positions + 14
        assert sibling.rotary_cos_sin.numel() == positions * 128
        sibling.ensure_rope_table_size(positions + 14)
        assert sibling.rotary_cos_sin.data_ptr() == old.rotary_cos_sin.data_ptr()
        replacement = _layer(DepMLAAttention, positions + 14)
        assert replacement.rotary_cos_sin.data_ptr() == old.rotary_cos_sin.data_ptr()
        assert old.rotary_cos_sin.numel() == (positions + 14) * 128
        del old, sibling, replacement
    gc.collect()
    assert original_mapping() is not None
    graph.replay()
    assert torch.equal(result, torch.tensor([1, 0, 0, 1, 1, 0], device="cuda"))
    del graph, result, indices, attrs
    gc.collect()
    assert original_mapping() is None


def test_last_view_waits_for_pending_stream_read():
    owner = {}
    table = identity_rope.get_identity_rope_table(owner, 131072, 64)
    if table is None:
        pytest.skip("CUDA VMM unavailable on this device")
    view = table[:, -2:].reshape(2)
    allocation = weakref.ref(table._k31_identity_mapping)
    del table
    owner.clear()
    gc.collect()
    assert allocation() is not None
    stream = torch.cuda.Stream()
    done = torch.cuda.Event()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        result = view.clone()
        done.record()
    del view
    gc.collect()
    assert allocation() is None and done.query()
    assert torch.equal(result, torch.tensor([1, 0], device="cuda"))
