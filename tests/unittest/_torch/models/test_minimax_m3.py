# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""Unit and integration tests for the MiniMax-M3 text bring-up.

Helper tests exercise config normalization, layer scheduling, and
routing-method scaling. ``test_text_checkpoint_loading`` loads the real
MiniMax-M3 checkpoint config / tokenizer / chat template, runs the
static keyspace coverage classifier on every key in the checkpoint's
safetensors index, and confirms that each ``language_model.*`` weight
is either mapped to a TRT-LLM text parameter (loaded) or intentionally
ignored with a documented reason. CUDA tests exercise attention module
construction and the multi-rank ADP negative-control path.
"""

from __future__ import annotations

import json
import os
from types import MethodType, SimpleNamespace
from typing import Any, Optional, Tuple
from unittest.mock import Mock, create_autospec

import pytest
import torch
from safetensors import safe_open
from test_common.interface_checks import mock_target, verify_instance
from torch import nn
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._higher_order_ops.auto_functionalize import auto_functionalized, auto_functionalized_v2
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from transformers import AutoConfig
from utils.llm_data import llm_models_root
from utils.util import skip_blackwell_geforce, skip_pre_blackwell

import tensorrt_llm._torch.models.modeling_minimaxm3 as modeling_minimaxm3
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha
from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs, AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import (
    MiniMaxM3MsaSparseAttention,
    MiniMaxM3SparseRuntimeBackend,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    MiniMaxM3KVCacheManagerV2,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import (
    MiniMaxM3SparseConfig,
    MiniMaxM3SparseMetadataParams,
    MiniMaxM3SparseParams,
    index_head_range,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
    MiniMaxM3MsaSparseAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_indexer import _group_max_reduce
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.compilation.remove_copy_pass import remove_copy_for_mutates_args
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.minimaxm3_weight_mapper import (
    MiniMaxM3HfWeightMapper,
)
from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import (
    convert_compressed_tensors_nvfp4_weights,
)
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3Attention,
    MiniMaxM3DecoderLayer,
    MiniMaxM3ForCausalLM,
    MiniMaxM3Model,
    MiniMaxM3MoE,
    MiniMaxM3QKVIndexerLinear,
    MiniMaxM3VLForConditionalGeneration,
    _build_swiglu_oai_dense_mlp,
    _dispatch_attention_over_live_tokens,
    _load_index_qk_proj_weights,
    _load_qkv_index_proj_weights,
    _minimax_m3_swiglu_oai,
    _moe_routed_output_is_global,
    _nvfp4_cache_supports_fused_write,
    _strip_language_model_prefix,
    _validate_sparse_attention_runtime_config,
    _wrap_dict_as_config,
    get_moe_layer_ids,
    get_sparse_disable_index_value_layer_ids,
    get_sparse_layer_ids,
    get_text_config,
    is_minimax_m3_vl_config,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import (
    _load_weights_impl_v2,
    apply_layerwise_quant_config,
    apply_quant_config_exclude_modules,
    fused_checkpoint_names,
    get_registered_model_class,
    remove_weights,
)
from tensorrt_llm._torch.modules.linear import _load_kv_cache_scales
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm._torch.moe.fused_moe.routing import (
    MiniMaxM2MoeRoutingMethod,
    MiniMaxM3MoeRoutingMethod,
)
from tensorrt_llm._torch.pyexecutor.model_loader import initialize_dummy_weights
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.llmapi import MiniMaxM3SparseAttentionConfig, RocketSparseAttentionConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_NUM_HIDDEN_LAYERS = 7
_SPARSE_FREQ = [0, 0, 0, 1, 1, 1, 1]
_DISABLE_INDEX_VALUE = [0, 0, 0, 1, 1, 1, 1]
_MOE_LAYER_FREQ = [0, 0, 0, 1, 1, 1, 1]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_registered_conditional_generation_text_forward():
    architecture = "MiniMaxM3SparseForConditionalGeneration"
    model_class = get_registered_model_class(architecture)
    assert model_class is MiniMaxM3VLForConditionalGeneration

    # The wrapper explicitly supports text-only checkpoints without a vision config.
    config = SimpleNamespace(
        model_type="minimax_m3",
        architectures=[architecture],
        hidden_size=512,
        intermediate_size=256,
        dense_intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=64,
        pad_token_id=None,
        image_token_index=62,
        video_token_index=63,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        use_gemma_norm=False,
        attention_output_gate=False,
        rope_theta=5000000,
        rotary_dim=64,
        partial_rotary_factor=0.5,
        hidden_act="swigluoai",
        use_qk_norm=True,
        qk_norm_type="per_head",
        tie_word_embeddings=False,
        shared_intermediate_size=3072,
        num_local_experts=128,
        num_experts_per_tok=4,
        n_shared_experts=1,
        scoring_func="sigmoid",
        use_routing_bias=True,
        moe_layer_freq=[0],
        num_mtp_modules=0,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        routed_scaling_factor=2.0,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_index_dim": 128,
            "sparse_num_index_heads": 4,
            "sparse_topk_blocks": 16,
            "sparse_block_size": 128,
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_score_type": "max",
            "sparse_disable_index_value": [0],
            "sparse_attention_freq": [0],
        },
        torch_dtype=torch.bfloat16,
    )
    model_config = ModelConfig(
        pretrained_config=config,
        sparse_attention_config=MiniMaxM3SparseAttentionConfig(implementation="triton"),
        max_num_tokens=3,
        max_seq_len=3,
    )
    model = model_class(model_config).cuda().eval()
    assert isinstance(model, MiniMaxM3VLForConditionalGeneration)
    assert model.vision_tower is None
    assert len(model.model.layers) == 1
    assert isinstance(model.model.layers[0], MiniMaxM3DecoderLayer)
    assert type(model.model.layers[0].self_attn.attn) is TrtllmAttention
    torch.testing.assert_close(
        model.mm_token_ids,
        torch.tensor([62, 63], dtype=torch.int32, device="cuda"),
    )

    generator = torch.Generator(device="cuda").manual_seed(153)
    for parameter in model.parameters():
        if parameter.ndim == 1:
            parameter.fill_(1)
        else:
            parameter.normal_(mean=0, std=0.02, generator=generator)

    metadata = TrtllmAttentionMetadata(
        max_num_requests=1,
        max_num_tokens=3,
        mapping=model_config.mapping,
        num_contexts=1,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        request_ids=[0],
    )
    metadata.max_seq_len = 3
    metadata.prepare()
    assert metadata.kv_cache_manager is None
    assert not metadata.kv_cache_params.use_cache

    input_ids = torch.tensor([1, 2, 3], dtype=torch.long, device="cuda")
    embeddings = model.model.embed_tokens(input_ids)
    logits = model(attn_metadata=metadata, input_ids=input_ids, return_context_logits=True)
    embedded_logits = model(
        attn_metadata=metadata,
        input_ids=None,
        inputs_embeds=embeddings.clone(),
        return_context_logits=True,
    )
    assert logits.shape == (3, config.vocab_size)
    assert logits.dtype == torch.float32
    assert logits.is_cuda
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, embedded_logits, atol=1e-2, rtol=1e-2)

    bypassed_logits = model.lm_head(model.model.norm(embeddings)).float()
    assert not torch.allclose(logits, bypassed_logits, atol=1e-2, rtol=1e-2)

    changed_ids = input_ids.clone()
    changed_ids[0] = 4
    changed_logits = model(
        attn_metadata=metadata, input_ids=changed_ids, return_context_logits=True
    )
    assert torch.isfinite(changed_logits).all()
    assert not torch.allclose(logits[-1], changed_logits[-1], atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "layout, expected",
    [
        ("packed", True),
        ("padded_planes", True),
        ("padded_heads", False),
        ("unaligned_planes", False),
        ("overlapping_heads", None),
        ("overlapping_planes", None),
        ("overlapping_pages", None),
        ("unpacked_rows", None),
        ("different_scale_pages", None),
        ("padded_scale_heads", None),
        ("cell_arena", True),
        ("cell_arena_resident", None),
        ("cell_arena_partial_cell_planes", None),
    ],
)
def test_nvfp4_cache_fused_layout_validation(layout: str, expected: bool | None) -> None:
    """Only valid layouts may fall back; invalid pools must fail before a write."""
    shape = (3, 2, 4, 128, 64)
    strides = [65536, 32768, 8192, 64, 1]
    # An offloaded layer's arenas hold one K cell per page index and each V cell three
    # cells after its K cell; only an offloaded layer's validation accepts them.
    arena = layout in ("cell_arena", "cell_arena_partial_cell_planes")
    if layout.startswith("cell_arena"):
        partial_cell = 64 if layout == "cell_arena_partial_cell_planes" else 0
        strides[:2] = [32768, 3 * 32768 + partial_cell]
    elif layout == "padded_planes":
        strides[:2] = [131072, 65536]
    elif layout == "padded_heads":
        strides[:3] = [131072, 65536, 16384]
    elif layout == "unaligned_planes":
        strides[:2] = [65538, 32769]
    elif layout == "overlapping_heads":
        strides[2] = 4096
    elif layout == "overlapping_planes":
        strides[1] = 16384
    elif layout == "overlapping_pages":
        strides[0] = 32768
    elif layout == "unpacked_rows":
        strides[3] = 65
    data = torch.empty_strided(shape, strides, dtype=torch.uint8)
    scales = torch.empty(
        (2 if layout == "different_scale_pages" else 3, 2, 4, 128, 8), dtype=torch.uint8
    )
    if layout == "padded_scale_heads":
        scales = torch.empty_strided(scales.shape, (16384, 8192, 2048, 8, 1), dtype=torch.uint8)
    elif layout.startswith("cell_arena"):
        scales = torch.empty_strided(scales.shape, (4096, 3 * 4096, 1024, 8, 1), dtype=torch.uint8)
    if expected is None:
        with pytest.raises(ValueError, match="MiniMax-M3 NVFP4"):
            _nvfp4_cache_supports_fused_write(data, scales, 4, arena=arena)
    else:
        assert _nvfp4_cache_supports_fused_write(data, scales, 4, arena=arena) is expected


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs"),
        ),
    ],
)
# A warmup forward creates the scale buffer inside inference mode.
@pytest.mark.parametrize("inference_mode", [False, True], ids=["eager", "inference_mode"])
def test_nvfp4_reload_preserves_attention_scale_storage(
    monkeypatch: pytest.MonkeyPatch, device: str, inference_mode: bool
) -> None:
    """The model reload hook updates eager and captured readers at stable addresses."""
    target = MiniMaxM3ForCausalLM.__new__(MiniMaxM3ForCausalLM)
    nn.Module.__init__(target)
    target.model_config = ModelConfig(pretrained_config=_make_text_config())
    target.config.use_gemma_norm = False
    target.model = nn.Module()
    decoder = nn.Module()
    decoder.self_attn = nn.Module()
    decoder.self_attn.attn = nn.Module()
    projection = nn.Module()
    projection.kv_scales = nn.Parameter(torch.ones(3, device=device), requires_grad=False)
    projection.inv_kv_scales = nn.Parameter(torch.ones(3, device=device), requires_grad=False)
    decoder.self_attn.qkv_proj = projection
    target.model.layers = nn.ModuleList([decoder])
    mapper = create_autospec(MiniMaxM3HfWeightMapper, instance=True, spec_set=True)

    def load_scales(self, *, weights, **kwargs):
        _load_kv_cache_scales(projection, [weights["k_scale"]], [weights["v_scale"]])

    monkeypatch.setattr(SpecDecOneEngineForCausalLM, "load_weights", load_scales)
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "1")
    with torch.inference_mode(inference_mode):
        k_scale, v_scale = _aligned_nvfp4_dequant_scales(
            decoder.self_attn.attn, projection.kv_scales
        )
    pointers = [
        x.data_ptr() for x in (projection.kv_scales, projection.inv_kv_scales, k_scale, v_scale)
    ]
    assert k_scale.data_ptr() % 16 == v_scale.data_ptr() % 16 == 0

    def read_scales():
        return torch.cat((k_scale, v_scale, projection.inv_kv_scales[1:]))

    graph = None
    captured = None
    if device == "cuda":
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = read_scales()
    target.load_weights(
        {"k_scale": torch.tensor(0.5), "v_scale": torch.tensor(0.25)}, weight_mapper=mapper
    )
    new_k, new_v = _aligned_nvfp4_dequant_scales(decoder.self_attn.attn, projection.kv_scales)
    assert [
        x.data_ptr() for x in (projection.kv_scales, projection.inv_kv_scales, new_k, new_v)
    ] == pointers
    expected = torch.tensor([0.5, 0.25, 2.0, 4.0], device=device)
    torch.testing.assert_close(read_scales(), expected)
    if graph is not None:
        graph.replay()
        torch.testing.assert_close(captured, expected)


class _M3CompositionExperts(nn.Module):
    def __init__(self, scheduler_kind: MoESchedulerKind) -> None:
        super().__init__()
        self.backend = SimpleNamespace(scheduler_kind=scheduler_kind)
        # M3 opts in, so a fused-comm layer hands back the global output.
        self.returns_global_routed_output = scheduler_kind == MoESchedulerKind.FUSED_COMM

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        del router_logits, kwargs
        return torch.full_like(hidden_states, 3.0)


class _M3CompositionShared(nn.Module):
    def forward(self, hidden_states: torch.Tensor, lora_params: dict | None = None) -> torch.Tensor:
        del lora_params
        return torch.full_like(hidden_states, 2.0)


class _M3CompositionAllReduce(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = []
        self.params = []

    def forward(
        self, value: torch.Tensor, *, all_reduce_params: object | None = None
    ) -> torch.Tensor:
        self.inputs.append(value.clone())
        self.params.append(all_reduce_params)
        return value * 4


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "scheduler_kind, expected, reduced_input",
    [
        (MoESchedulerKind.EXTERNAL_COMM, 20.0, 5.0),
        (MoESchedulerKind.FUSED_COMM, 11.0, 2.0),
    ],
)
def test_minimax_m3_moe_reduces_only_local_terms(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_kind: MoESchedulerKind,
    expected: float,
    reduced_input: float,
) -> None:
    """An already-global routed result must not enter M3's TP AllReduce."""
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_minimaxm3.maybe_execute_in_parallel",
        lambda routed, shared, *_args, **_kwargs: (routed(), shared()),
    )
    allreduce = _M3CompositionAllReduce()
    monkeypatch.setattr(modeling_minimaxm3, "AllReduce", Mock(return_value=allreduce))
    monkeypatch.setattr(
        modeling_minimaxm3, "create_moe", Mock(return_value=_M3CompositionExperts(scheduler_kind))
    )
    monkeypatch.setattr(
        modeling_minimaxm3, "_build_swiglu_oai_dense_mlp", Mock(return_value=_M3CompositionShared())
    )
    monkeypatch.setattr(
        modeling_minimaxm3.MiniMaxM3Gate, "forward", lambda self, hidden_states: hidden_states
    )
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=None))
    moe = MiniMaxM3MoE(
        model_config=ModelConfig(
            pretrained_config=_make_text_config(),
            mapping=Mapping(world_size=2, rank=0, tp_size=2),
        ),
        aux_stream_dict={AuxStreamType.MoeShared: None},
    )

    hidden_states = torch.ones((2, 4))
    output = moe(hidden_states, SimpleNamespace(all_rank_num_tokens=None))

    torch.testing.assert_close(output, torch.full_like(hidden_states, expected))
    assert len(allreduce.inputs) == 1
    torch.testing.assert_close(allreduce.inputs[0], torch.full_like(hidden_states, reduced_input))
    assert allreduce.params == [None]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "scheduler_kind, expected_post_fusion",
    [
        (MoESchedulerKind.EXTERNAL_COMM, True),
        (MoESchedulerKind.FUSED_COMM, False),
    ],
)
def test_minimax_m3_decoder_layer_sets_post_fusion_from_moe_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_kind: MoESchedulerKind,
    expected_post_fusion: bool,
) -> None:
    """A fused-communication MoE must not schedule a second boundary reduction."""

    monkeypatch.setenv("TRTLLM_MINIMAX_M3_EAGER_FUSION_DISABLED", "0")

    class _DecoderComponent(nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            super().__init__()

    class _DecoderMoE(_DecoderComponent):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.backend = SimpleNamespace(scheduler_kind=scheduler_kind)
            self.returns_global_routed_output = scheduler_kind == MoESchedulerKind.FUSED_COMM
            self.routed_output_is_global = _moe_routed_output_is_global(self)

    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_minimaxm3.MiniMaxM3Attention",
        _DecoderComponent,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_minimaxm3.MiniMaxM3MoE",
        _DecoderMoE,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_minimaxm3.RMSNorm",
        _DecoderComponent,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_minimaxm3.AllReduce",
        _DecoderComponent,
    )
    model_config = ModelConfig(
        pretrained_config=_make_text_config(),
        mapping=Mapping(world_size=2, rank=0, tp_size=2),
    )

    layer = MiniMaxM3DecoderLayer(
        model_config=model_config,
        layer_idx=3,
        aux_stream_dict={
            AuxStreamType.Attention: None,
            AuxStreamType.MoeShared: None,
        },
    )

    assert layer.enable_fusion
    assert layer.pre_feed_forward_fusion
    assert layer.post_feed_forward_fusion is expected_post_fusion


@pytest.mark.parametrize(
    "sparse_attention_config",
    [None, RocketSparseAttentionConfig()],
)
def test_validate_sparse_attention_runtime_config_rejects_wrong_backend(
    sparse_attention_config: MiniMaxM3SparseAttentionConfig | RocketSparseAttentionConfig | None,
) -> None:
    model_config = ModelConfig(
        pretrained_config=_make_text_config(),
        sparse_attention_config=sparse_attention_config,
    )

    with pytest.raises(ValueError, match="algorithm='minimax_m3'"):
        _validate_sparse_attention_runtime_config(model_config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("implementation", [None, "triton", "msa"])
@pytest.mark.parametrize("kv_algo", [None, QuantAlgo.FP8, QuantAlgo.NVFP4])
def test_validate_sparse_attention_runtime_config_backend_selection(
    monkeypatch: pytest.MonkeyPatch,
    implementation: str | None,
    kv_algo: QuantAlgo | None,
) -> None:
    sparse_config = MiniMaxM3SparseAttentionConfig()
    if implementation is not None:
        sparse_config.implementation = implementation
    model_config = ModelConfig(
        pretrained_config=_make_text_config(),
        sparse_attention_config=sparse_config,
    )
    if kv_algo is not None:
        model_config.quant_config = QuantConfig(kv_cache_quant_algo=kv_algo)
    warning = create_autospec(modeling_minimaxm3.logger.warning_once, spec_set=True)
    monkeypatch.setattr(
        modeling_minimaxm3.logger,
        "warning_once",
        (warning),
    )

    if kv_algo == QuantAlgo.NVFP4 and implementation != "msa":
        with pytest.raises(ValueError, match="NVFP4 KV cache requires.*implementation='msa'"):
            _validate_sparse_attention_runtime_config(model_config)
    else:
        _validate_sparse_attention_runtime_config(model_config)

    if implementation != "msa":
        warning.assert_called_once()
        assert "implementation='msa'" in warning.call_args.args[0]
        assert "recommended" in warning.call_args.args[0]
    else:
        warning.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("indexer_kv_dtype", ["fp8", "nvfp4"])
@pytest.mark.parametrize("kv_algo", [QuantAlgo.FP8, QuantAlgo.NVFP4])
def test_validate_fused_projection_requires_quantized_main_kv_cache(
    kv_algo: QuantAlgo, indexer_kv_dtype: str
) -> None:
    sparse_config = MiniMaxM3SparseAttentionConfig(
        implementation="msa",
        indexer_kv_dtype=indexer_kv_dtype,
        fuse_qkv_index_projection=True,
    )
    model_config = ModelConfig(
        pretrained_config=_make_text_config(),
        sparse_attention_config=sparse_config,
    )
    with pytest.raises(ValueError, match="requires an FP8 or NVFP4 main KV cache"):
        _validate_sparse_attention_runtime_config(model_config)

    model_config.quant_config = QuantConfig(kv_cache_quant_algo=kv_algo)
    _validate_sparse_attention_runtime_config(model_config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("attention_dp", [False, True])
def test_fused_qkv_index_projection_preserves_index_head_groups(
    tp_size: int, attention_dp: bool
) -> None:
    cfg = MiniMaxM3SparseAttentionConfig(
        implementation="msa",
        indexer_kv_dtype="fp8",
        fuse_qkv_index_projection=True,
        num_attention_heads=64,
        num_key_value_heads=4,
    )
    sparse_params = cfg.to_sparse_params()
    metadata_params = cfg.to_sparse_metadata_params()
    checkpoint_cfg = cfg.model_copy(
        update={"num_attention_heads": None, "num_key_value_heads": None}
    )
    checkpoint = SimpleNamespace(num_attention_heads=64, num_key_value_heads=4)
    assert checkpoint_cfg.to_sparse_params(pretrained_config=checkpoint) == sparse_params
    assert checkpoint_cfg.to_sparse_metadata_params(pretrained_config=checkpoint) == metadata_params
    mapping = SimpleNamespace(tp_size=tp_size, tp_rank=0, enable_attention_dp=attention_dp)
    local_q_heads = 64 if attention_dp else 64 // tp_size
    local_kv_heads = 4 if attention_dp else max(4 // tp_size, 1)

    assert sparse_params.fuse_qkv_index_projection is True
    assert metadata_params.sharded_head_counts(mapping) == (local_q_heads, local_kv_heads)
    assert metadata_params.num_index_heads == 4
    assert metadata_params.sharded_index_head_count(mapping) == local_kv_heads
    kernel_cfg = MiniMaxM3SparseConfig.from_sparse_params(
        sparse_params, num_q_heads=local_q_heads, num_kv_heads=local_kv_heads, head_dim=128
    )
    assert kernel_cfg.num_index_heads == local_kv_heads

    compatibility_cfg = cfg.model_copy(update={"fuse_qkv_index_projection": False})
    assert compatibility_cfg.to_sparse_metadata_params() == metadata_params
    compatibility_kernel_cfg = MiniMaxM3SparseConfig.from_sparse_params(
        compatibility_cfg.to_sparse_params(),
        num_q_heads=local_q_heads,
        num_kv_heads=local_kv_heads,
        head_dim=128,
    )
    # Rank zero keeps its own index/KV pairs, not a max over other ranks'
    # index heads. Each head favors a distinct block to expose misgrouping.
    scores = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0])).unsqueeze(-1)
    fused_scores = _group_max_reduce(scores[:local_kv_heads], kernel_cfg)
    reference_scores = _group_max_reduce(scores[:local_kv_heads], compatibility_kernel_cfg)
    torch.testing.assert_close(fused_scores, reference_scores)
    expected_blocks = torch.arange(local_kv_heads)
    torch.testing.assert_close(fused_scores.argmax(dim=1).flatten(), expected_blocks)
    with pytest.raises(ValueError, match=r"requires the 'msa' implementation"):
        MiniMaxM3SparseAttentionConfig(implementation="triton", fuse_qkv_index_projection=True)
    with pytest.raises(ValueError, match=r"requires indexer_kv_dtype='fp8'"):
        MiniMaxM3SparseAttentionConfig(implementation="msa", fuse_qkv_index_projection=True)


@pytest.mark.cpu_only
def test_minimax_m3_uses_one_engine_speculative_base() -> None:
    assert issubclass(MiniMaxM3ForCausalLM, SpecDecOneEngineForCausalLM)


@pytest.mark.cpu_only
def test_setup_aliases_preserves_one_engine_draft_weight_loading() -> None:
    loaded = []

    class DraftModel:
        shares_target_kv_cache = True

        def load_weights_from_target_model(self, target) -> None:
            loaded.append(target)

    target = MiniMaxM3ForCausalLM.__new__(MiniMaxM3ForCausalLM)
    layers = [
        SimpleNamespace(input_layernorm=object()),
        SimpleNamespace(input_layernorm=object()),
    ]
    final_norm = object()
    object.__setattr__(target, "draft_model", DraftModel())
    object.__setattr__(target, "model", SimpleNamespace(layers=layers, norm=final_norm))

    target.setup_aliases()

    assert loaded == [target]
    assert layers[0].next_layer_layernorm is layers[1].input_layernorm
    assert layers[1].next_layer_layernorm is final_norm


@pytest.mark.cpu_only
def test_eagle_capture_precedes_next_layer_norm() -> None:
    class CaptureMetadata:
        def __init__(self) -> None:
            self.captured = None

        def is_layer_capture(self, layer_idx: int) -> bool:
            return layer_idx == 25

        def maybe_capture_hidden_states(self, layer_idx, hidden_states, residual) -> None:
            self.captured = (layer_idx, hidden_states.clone(), residual.clone())

    layer = SimpleNamespace(
        layer_idx=25,
        _apply_pre_feed_forward_norm=lambda hidden, residual: (hidden + 1, residual + 2),
        block_sparse_moe=lambda hidden, unused_metadata, **unused_kwargs: hidden + 3,
        _feed_forward_all_reduce_params=lambda: None,
        _apply_next_layer_layernorm=lambda hidden, residual: (hidden + 10, residual + 20),
    )
    spec_metadata = CaptureMetadata()
    hidden_states = torch.tensor([1.0])
    residual = torch.tensor([2.0])

    output, output_residual = MiniMaxM3DecoderLayer.forward_MoE(
        (layer),
        hidden_states,
        (SimpleNamespace()),
        residual,
        spec_metadata,
    )

    assert spec_metadata.captured is not None
    layer_idx, captured_hidden, captured_residual = spec_metadata.captured
    assert layer_idx == 25
    torch.testing.assert_close(captured_hidden, torch.tensor([5.0]))
    torch.testing.assert_close(captured_residual, torch.tensor([4.0]))
    torch.testing.assert_close(output, torch.tensor([15.0]))
    torch.testing.assert_close(output_residual, torch.tensor([24.0]))


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["horizontal", "offload_fallback", "resident_declined"])
def test_piecewise_attention_boundary_runs_horizontal_producer(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The packed boundary runs the producer; only an offloaded layer may fall back without it."""
    horizontal_available = case == "horizontal"

    class FakeAttentionLayer:
        def __init__(self) -> None:
            self.producer_shapes = None
            self.layer_idx = 3
            self.q_size, self.kv_size = 3, 1
            self.index_q_size = self.index_k_size = 1

        def _fused_fp8_qkv_indexer_norm_rope_kv_insert(self, packed, position_ids, attn_metadata):
            self.producer_shapes = (
                tuple(packed.shape),
                tuple(position_ids.shape),
                attn_metadata.num_tokens,
            )
            return (packed[:, :3].clone(), packed[:, :1].clone()) if horizontal_available else None

        def _sparse_projection_norm_rope(self, positions, hidden, metadata, main, index):
            assert hidden is None
            assert positions.shape == (1, metadata.num_tokens)
            return (*main.split([3, 1, 1], dim=-1), *index.split([1, 1], dim=-1))

        def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k, attn_metadata, output) -> None:
            if horizontal_available:
                assert k is None and v is None and idx_k is None
            else:
                assert k.shape == v.shape == idx_k.shape == (attn_metadata.num_tokens, 1)
            assert idx_q.shape == (attn_metadata.num_tokens, 1)
            output.copy_(q)

    metadata = AttentionMetadata(max_num_requests=1, max_num_tokens=4)
    metadata._num_tokens = 2
    if case == "offload_fallback":
        # An offloaded layer the producer declines.
        metadata.sparse_offload_state = object()
        metadata.kv_cache_manager = SimpleNamespace(offloads_layer=lambda layer_idx: layer_idx == 3)
    layer = FakeAttentionLayer()
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (metadata, layer)),
    )
    packed = torch.arange(28, dtype=torch.float32).reshape(4, 7)
    position_ids = torch.arange(4, dtype=torch.int32).reshape(1, 4)
    output = torch.full((4, 3), -1.0)

    def run() -> None:
        modeling_minimaxm3.minimax_m3_attn_custom_op_inplace(
            None,
            None,
            None,
            None,
            None,
            packed,
            position_ids,
            "3",
            output,
        )

    if case == "resident_declined":
        with pytest.raises(RuntimeError, match="fused horizontal producer is required"):
            run()
        return
    run()

    assert layer.producer_shapes == ((2, 7), (1, 2), 2)
    torch.testing.assert_close(output[:2], packed[:2, :3])
    # The dispatch clips to the live tokens and leaves the pad rows as they came.
    torch.testing.assert_close(output[2:], torch.full((2, 3), -1.0))


@pytest.mark.cpu_only
def test_piecewise_projection_fake_preserves_padded_hidden_rows(monkeypatch) -> None:
    projection = object.__new__(MiniMaxM3QKVIndexerLinear)
    nn.Module.__init__(projection)
    projection.local_output_sizes = (3, 4)
    layer = SimpleNamespace(qkv_proj=projection)
    metadata = AttentionMetadata(max_num_requests=1, max_num_tokens=256)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (metadata, layer)),
    )
    hidden_states = torch.randn(256, 5)
    position_ids = torch.arange(6).reshape(1, 6)

    packed = modeling_minimaxm3._minimax_m3_qkv_index_proj_fake(hidden_states, position_ids, "3")

    # The real GEMM projects every padded hidden row. Position IDs remain an
    # input solely to carry the unpadded token symbol to the piecewise segment.
    assert packed.shape == (hidden_states.shape[0], 7)


@pytest.mark.cpu_only
def test_piecewise_fused_projection_preserves_input_token_dimension(monkeypatch) -> None:
    """Do not inherit a bucket-specialized token dimension from the GEMM output."""
    packed = torch.randn(2, 7)
    captured = {}
    metadata = AttentionMetadata(max_num_requests=1, max_num_tokens=6)
    metadata._num_tokens = 6

    def fake_boundary(q, k, v, idx_q, idx_k, packed_arg, position_ids, layer_idx, output):
        assert q is None and k is None and v is None
        assert idx_q is None and idx_k is None
        captured["packed"] = packed_arg
        captured["position_ids"] = position_ids
        captured["output_shape"] = tuple(output.shape)
        output.zero_()

    layer = SimpleNamespace(
        enable_fused_qkv_index_projection=True,
        qkv_proj=lambda hidden_states: packed,
        attn=(Mock(spec_set=MiniMaxM3SparseRuntimeBackend)),  # Non-MSA compatibility path.
        register_to_config=True,
        num_heads=1,
        head_dim=3,
        attn_activation_dtype=torch.float32,
        layer_idx_str="3",
        o_proj=lambda output, all_reduce_params: output,
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (metadata, layer)),
    )

    def _mock_compiling() -> bool:
        return True

    monkeypatch.setattr(modeling_minimaxm3, "is_torch_compiling", _mock_compiling)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "maybe_bcg_minimax_m3_attn_custom_op_inplace",
        fake_boundary,
    )
    hidden_states = torch.randn(4, 5)
    position_ids = torch.arange(6).reshape(1, 6)

    result = MiniMaxM3Attention._sparse_forward(
        (layer),
        position_ids=position_ids,
        hidden_states=hidden_states,
        attn_metadata=metadata,
    )

    assert captured["packed"] is packed
    assert captured["position_ids"] is position_ids
    assert captured["output_shape"] == (position_ids.shape[-1], 3)
    assert result.shape == (position_ids.shape[-1], 3)


@pytest.mark.cpu_only
def test_piecewise_captured_producer_preserves_symbolic_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain an unbacked symbolic token count in both fake query outputs."""
    layer = SimpleNamespace(q_size=1024, index_q_size=128)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (None, layer)),
    )
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        num_tokens = mode.shape_env.create_unbacked_symint()
        hidden = torch.empty((num_tokens, 512), dtype=torch.bfloat16)
        positions = torch.empty((1, num_tokens), dtype=torch.int32)
        kv_cache = torch.empty((2, 2, 1, 128, 128), dtype=torch.float8_e4m3fn)
        index_cache = torch.empty((2, 1, 128, 128), dtype=torch.float8_e4m3fn)
        slots = torch.empty((4096,), dtype=torch.int32)
        q, idx_q = torch.ops.trtllm.minimax_m3_fused_sparse_qkv_producer(
            hidden, positions, kv_cache, index_cache, None, slots, "3"
        )
    for output, width in ((q, 1024), (idx_q, 128)):
        assert output.shape[0].node.expr == num_tokens.node.expr
        assert output.shape[1] == width
        assert output.dtype == torch.float8_e4m3fn


@pytest.mark.cpu_only
@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
def test_piecewise_captures_horizontal_producer_before_attention(
    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
) -> None:
    """Run the captured producer before eager sparse attention consumes caches."""
    backend = object.__new__(MiniMaxM3MsaSparseAttention)
    backend.indexer_kv_dtype = "fp8"
    packed = torch.empty((4, 7), dtype=torch.bfloat16)
    q = torch.empty((4, 3), dtype=torch.float8_e4m3fn)
    idx_q = torch.empty((4, 1), dtype=torch.float8_e4m3fn)
    output = torch.empty((4, 3), dtype=torch.bfloat16)
    kv_cache = torch.empty(8, dtype=torch.float8_e4m3fn)
    index_cache = torch.empty_like(kv_cache)
    scale_cache = torch.empty(8, dtype=torch.uint8) if kv_dtype == "nvfp4" else None
    slots = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    metadata = Mock(
        spec_set=MiniMaxM3MsaSparseAttentionMetadata,
        num_tokens=2,
        kv_cache_manager=None,
        msa_layer_cache_tensors={3: (kv_cache, index_cache, scale_cache)},
        msa_out_cache_loc=slots,
        sparse_offload_state=None,
    )
    layer = SimpleNamespace(
        enable_fused_qkv_index_projection=True,
        register_to_config=True,
        attn=backend,
        main_kv_is_fp8=kv_dtype == "fp8",
        main_kv_is_nvfp4=kv_dtype == "nvfp4",
        layer_idx=3,
        layer_idx_str="3",
        qkv_proj=Mock(return_value=packed),
        _fused_fp8_qkv_indexer_norm_rope_kv_insert=Mock(return_value=(q, idx_q)),
        _forward_attention_core=Mock(return_value=output),
        o_proj=lambda output, all_reduce_params: output,
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "is_torch_compiling",
        (lambda: True),
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (metadata, layer)),
    )
    hidden = torch.empty((4, 5), dtype=torch.bfloat16)
    positions = torch.arange(4).reshape(1, 4)
    result = MiniMaxM3Attention._sparse_forward(
        (layer),
        positions,
        hidden,
        (metadata),
    )
    assert result is output
    layer.qkv_proj.assert_called_once_with(hidden)
    layer._fused_fp8_qkv_indexer_norm_rope_kv_insert.assert_called_once_with(
        packed, positions, metadata, cache_tensors=(kv_cache, index_cache, scale_cache, slots)
    )
    layer._forward_attention_core.assert_called_once_with(q, None, None, idx_q, None, metadata)


@pytest.mark.cpu_only
def test_piecewise_captured_producer_rejects_unavailable_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported fused geometry without an eager fallback in capture."""
    layer = SimpleNamespace(
        qkv_proj=Mock(side_effect=lambda hidden: hidden.clone()),
        _fused_fp8_qkv_indexer_norm_rope_kv_insert=Mock(return_value=None),
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda _: (None, layer)),
    )
    with pytest.raises(RuntimeError) as exc:
        torch.ops.trtllm.minimax_m3_fused_sparse_qkv_producer(
            torch.zeros(2, 4),
            torch.arange(2),
            torch.zeros(4),
            torch.zeros(4),
            None,
            torch.arange(2, dtype=torch.int32),
            "3",
        )
    assert str(exc.value) == "MiniMax-M3 piecewise graph requires the fused sparse QKV producer."
    layer._fused_fp8_qkv_indexer_norm_rope_kv_insert.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize("restore_inplace", [False, True])
def test_piecewise_captured_producer_declares_cache_mutations(
    monkeypatch: pytest.MonkeyPatch,
    restore_inplace: bool,
    nvfp4: bool,
) -> None:
    """Real custom-op schema/AOT checks with CPU cache writes in place of CUDA math."""

    def producer(
        packed: torch.Tensor,
        positions: torch.Tensor,
        metadata: object,
        *,
        cache_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Emulate native cache writes using only the explicit tensor arguments."""
        kv_cache, index_cache, scale_cache, slots = cache_tensors
        # Deliberately use only the explicit caches, not the runtime metadata.
        valid = slots >= 0
        indices = slots[valid].long()
        kv_cache.index_copy_(0, indices, packed[valid, :3].float())
        index_cache.index_copy_(0, indices, packed[valid, :1].float() + 1)
        if scale_cache is not None:
            scale_cache.index_copy_(0, indices, packed[valid, :1].float() + 2)
        return packed[:, :3].to(torch.float8_e4m3fn), packed[:, :1].to(torch.float8_e4m3fn)

    layer = SimpleNamespace(
        q_size=3,
        index_q_size=1,
        qkv_proj=lambda hidden: hidden + 2,
        _fused_fp8_qkv_indexer_norm_rope_kv_insert=producer,
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda _: (None, layer)),
    )
    op = torch.ops.trtllm.minimax_m3_fused_sparse_qkv_producer.default
    assert {
        arg.name for arg in op._schema.arguments if arg.alias_info and arg.alias_info.is_write
    } == {"kv_cache", "index_k_cache", "kv_scale_cache"}
    hidden = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    positions = torch.arange(4)
    kv_cache = torch.zeros(8, 3)
    index_cache = torch.zeros(8, 1)
    scale_cache = torch.zeros(8, 1) if nvfp4 else None
    slots = torch.tensor([1, 3, -1, -1], dtype=torch.int32)
    args = (hidden, positions, kv_cache, index_cache, scale_cache, slots, "3")
    assert all(result == "SUCCESS" for result in torch.library.opcheck(op, args).values())

    def run(
        hidden: torch.Tensor,
        positions: torch.Tensor,
        main: torch.Tensor,
        index: torch.Tensor,
        scales: torch.Tensor | None,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Expose query results and immediate observations of the live caches."""
        q, idx_q = op(hidden, positions, main, index, scales, slots, "3")
        observed_scales = () if scales is None else (scales.clone(),)
        return q.float(), idx_q.float(), main.clone(), index.clone(), *observed_scales

    optimized_graphs = []

    def optimize(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        """Apply the production in-place recovery pass and inspect its aliases."""
        remove_copy_for_mutates_args(gm.graph)
        gm.graph.lint()
        gm.recompile()
        producer_nodes = [node for node in gm.graph.nodes if node.target == op]
        assert len(producer_nodes) == 1
        # No full-pool functionalization clones between the graph inputs and
        # the producer: MSA's eager boundary must observe the original pools.
        assert producer_nodes[0].kwargs["kv_cache"].op == "placeholder"
        assert producer_nodes[0].kwargs["index_k_cache"].op == "placeholder"
        scale_arg = producer_nodes[0].kwargs["kv_scale_cache"]
        assert (scale_arg.op == "placeholder") if nvfp4 else (scale_arg is None)
        assert all(
            node.target not in (auto_functionalized, auto_functionalized_v2)
            for node in gm.graph.nodes
        )
        optimized_graphs.append(gm)
        return make_boxed_func(gm.forward)

    # Match the production backend's functionalization version.
    monkeypatch.setattr(torch._inductor.config, "enable_auto_functionalized_v2", False)
    compiled = torch.compile(
        run,
        backend=aot_autograd(fw_compiler=optimize) if restore_inplace else "aot_eager",
        fullgraph=True,
    )
    for offset in (0, 4):
        kv_cache.zero_()
        index_cache.zero_()
        if nvfp4:
            scale_cache.zero_()
        q, idx_q, observed_main, observed_index, *observed_scales = compiled(
            hidden + offset, positions, kv_cache, index_cache, scale_cache, slots
        )
        packed = hidden + offset + 2
        expected_main = torch.zeros_like(kv_cache)
        expected_index = torch.zeros_like(index_cache)
        expected_main[[1, 3]] = packed[:2, :3]
        expected_index[[1, 3]] = packed[:2, :1] + 1
        torch.testing.assert_close(kv_cache, expected_main)
        torch.testing.assert_close(index_cache, expected_index)
        torch.testing.assert_close(observed_main, expected_main)
        torch.testing.assert_close(observed_index, expected_index)
        if nvfp4:
            expected_scales = torch.zeros_like(scale_cache)
            expected_scales[[1, 3]] = packed[:2, :1] + 2
            torch.testing.assert_close(scale_cache, expected_scales)
            torch.testing.assert_close(observed_scales, [expected_scales])
        else:
            assert observed_scales == []
        torch.testing.assert_close(q, packed[:, :3].to(torch.float8_e4m3fn).float())
        torch.testing.assert_close(idx_q, packed[:, :1].to(torch.float8_e4m3fn).float())
        torch.testing.assert_close(slots, torch.tensor([1, 3, -1, -1], dtype=torch.int32))
    if restore_inplace:
        assert len(optimized_graphs) == 1


@pytest.mark.cpu_only
def test_piecewise_unfused_indexer_keeps_cache_write_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep index-cache mutation outside capture when projections are separate."""
    backend = object.__new__(MiniMaxM3MsaSparseAttention)
    backend.indexer_kv_dtype = "fp8"
    q, k, v, idx_q, idx_k = [torch.empty((4, 128), dtype=torch.float8_e4m3fn) for _ in range(5)]
    metadata = AttentionMetadata(max_num_requests=1, max_num_tokens=4)
    metadata._num_tokens = 2
    layer = SimpleNamespace(
        enable_fused_qkv_index_projection=False,
        register_to_config=True,
        attn=backend,
        _emit_fp8_main_qkv=lambda: True,
        qkv_proj=Mock(return_value=torch.empty((4, 384), dtype=torch.bfloat16)),
        index_qk_proj=Mock(return_value=torch.empty((4, 256), dtype=torch.bfloat16)),
        _fused_qk_norm_rope=Mock(
            side_effect=[torch.cat((q, k, v), dim=-1), torch.cat((idx_q, idx_k), dim=-1)]
        ),
        _fused_fp8_index_qk_norm_rope=Mock(),
        _split_main_qkv=lambda tensor: (q, k, v),
        _split_index_qk=lambda tensor: (idx_q, idx_k),
        num_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        sparse_num_index_heads=1,
        sparse_index_dim=128,
        q_norm=object(),
        k_norm=object(),
        index_q_norm=object(),
        index_k_norm=object(),
        ln_events=(None, None),
        aux_stream=None,
        _forward_attention_core=Mock(return_value=torch.empty((4, 128), dtype=torch.bfloat16)),
        o_proj=lambda output, all_reduce_params: output,
    )
    layer._sparse_projection_norm_rope = MethodType(
        MiniMaxM3Attention._sparse_projection_norm_rope, layer
    )
    monkeypatch.setattr(modeling_minimaxm3, "is_torch_compiling", lambda: True)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "maybe_execute_in_parallel",
        (lambda first, second, *args, **kwargs: (first(), second())),
    )
    MiniMaxM3Attention._sparse_forward(
        (layer),
        torch.arange(4).reshape(1, 4),
        torch.empty((4, 128), dtype=torch.bfloat16),
        metadata,
    )
    layer._fused_fp8_index_qk_norm_rope.assert_not_called()
    assert layer._fused_qk_norm_rope.call_count == 2
    assert all(call.kwargs["out_fp8"] for call in layer._fused_qk_norm_rope.call_args_list)
    layer._forward_attention_core.assert_called_once_with(q, k, v, idx_q, idx_k, metadata)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("indexer_dtype", "caches_prewritten"),
    [("fp8", False), ("fp8", True), ("bf16", False)],
    ids=["unfused-fp8", "fused-fp8", "bf16"],
)
def test_piecewise_attention_boundary_preserves_indexer_cache_contract(
    monkeypatch: pytest.MonkeyPatch, indexer_dtype: str, caches_prewritten: bool
) -> None:
    """Exercise the real MSA indexer after live-row slicing and cache insertion."""
    dtype = torch.float8_e4m3fn if indexer_dtype == "fp8" else torch.bfloat16
    q, k, v, idx_q, idx_k = [torch.full((4, 128), value).to(dtype) for value in range(1, 6)]
    index_cache = torch.zeros((4, 1, 1, 128), dtype=dtype)
    expected_cache = torch.zeros_like(index_cache)
    expected_cache[:2, 0, 0].copy_(idx_k[:2])
    if caches_prewritten:
        index_cache.copy_(expected_cache)
    selected_blocks = torch.zeros(2, 1, 16, dtype=torch.int32)
    attn_metadata = Mock(
        spec_set=MiniMaxM3MsaSparseAttentionMetadata,
        num_tokens=2,
        kv_cache_manager=None,
        msa_decode_span=None,
        msa_idx_k_cache=Mock(return_value=index_cache),
        msa_write_idx_k=Mock(),
        msa_prefill_proxy_plan=None,
        msa_prefill_n_valid_blocks=None,
        _msa_prefill_identity=None,
        msa_prefill_proxy_kv_indices=torch.tensor([0, 1], dtype=torch.int32),
        msa_qo_lens_cpu=torch.tensor([2], dtype=torch.int32),
        msa_kv_lens_cpu=torch.tensor([2], dtype=torch.int32),
        msa_qo_offset_cpu=torch.tensor([0], dtype=torch.int32),
    )

    def write_caches(
        live_k: torch.Tensor,
        live_v: torch.Tensor,
        live_idx_k: torch.Tensor,
        metadata: AttentionMetadata,
        *,
        kv_scale_orig_quant: torch.Tensor | None = None,
    ) -> None:
        """Replace only CUDA scatter math, retaining the live cache-write inputs."""
        assert kv_scale_orig_quant is None
        assert metadata is attn_metadata
        torch.testing.assert_close(live_k.float(), k[:2].float())
        torch.testing.assert_close(live_v.float(), v[:2].float())
        torch.testing.assert_close(live_idx_k.float(), idx_k[:2].float())
        index_cache[:2, 0, 0].copy_(live_idx_k)

    def select_blocks(
        live_idx_q: torch.Tensor, cache: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        """Require the cache write to precede selection, without running CUDA scoring."""
        assert cache is index_cache
        torch.testing.assert_close(cache.float(), expected_cache.float())
        torch.testing.assert_close(live_idx_q.flatten(1).float(), idx_q[:2].float())
        return selected_blocks

    backend = object.__new__(MiniMaxM3MsaSparseAttention)
    backend.layer_idx = 3
    backend.indexer_kv_dtype = indexer_dtype
    backend.m3_config = SimpleNamespace(num_index_heads=1, sparse_index_dim=128)
    backend.write_layer_caches = Mock(side_effect=write_caches)
    backend.indexer = SimpleNamespace(select_blocks=Mock(side_effect=select_blocks))
    backend.forward = Mock()
    layer = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
    layer.attn = backend
    layer.is_sparse_attention_layer = True
    layer.main_kv_is_nvfp4 = False
    output = torch.empty((4, 128), dtype=torch.bfloat16)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda layer_idx: (attn_metadata, layer)),
    )
    modeling_minimaxm3.minimax_m3_attn_custom_op_inplace(
        q,
        None if caches_prewritten else k,
        None if caches_prewritten else v,
        idx_q,
        None if caches_prewritten else idx_k,
        None,
        None,
        "3",
        output,
    )

    assert backend.write_layer_caches.call_count == (0 if caches_prewritten else 1)
    attn_metadata.msa_write_idx_k.assert_not_called()
    attn_metadata.msa_idx_k_cache.assert_called_once_with(3)
    backend.indexer.select_blocks.assert_called_once()
    backend.forward.assert_called_once()
    called_q, called_k, called_v, called_metadata = backend.forward.call_args.args
    assert called_k is None and called_v is None
    torch.testing.assert_close(called_q.float(), q[:2].float())
    assert called_metadata is attn_metadata
    forward_args = backend.forward.call_args.kwargs["forward_args"]
    assert forward_args.output.shape == (2, 128)
    assert forward_args.output.data_ptr() == output.data_ptr()
    assert forward_args.sparse_backend_args.topk_indices is selected_blocks


def test_model_init_validates_sparse_attention_runtime_config() -> None:
    model_config = ModelConfig(
        pretrained_config=_make_text_config(),
        sparse_attention_config=None,
    )

    with pytest.raises(ValueError, match="algorithm='minimax_m3'"):
        MiniMaxM3Model(model_config)


def _make_text_config():
    """Build a SimpleNamespace mimicking the real M3 text config (trimmed)."""
    sparse_attention_config = {
        "use_sparse_attention": True,
        "sparse_index_dim": 128,
        "sparse_num_index_heads": 4,
        "sparse_topk_blocks": 16,
        "sparse_block_size": 128,
        "sparse_init_block": 0,
        "sparse_local_block": 1,
        "sparse_score_type": "max",
        "sparse_disable_index_value": list(_DISABLE_INDEX_VALUE),
        "sparse_attention_freq": list(_SPARSE_FREQ),
    }
    return SimpleNamespace(
        model_type="minimax_m3",
        hidden_size=6144,
        intermediate_size=3072,
        num_hidden_layers=_NUM_HIDDEN_LAYERS,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=200064,
        max_position_embeddings=524288,
        rms_norm_eps=1e-06,
        use_gemma_norm=True,
        attention_output_gate=False,
        rope_theta=5000000,
        rotary_dim=64,
        partial_rotary_factor=0.5,
        hidden_act="swigluoai",
        use_qk_norm=True,
        qk_norm_type="per_head",
        tie_word_embeddings=False,
        dense_intermediate_size=12288,
        shared_intermediate_size=3072,
        num_local_experts=128,
        num_experts_per_tok=4,
        n_shared_experts=1,
        scoring_func="sigmoid",
        use_routing_bias=True,
        moe_layer_freq=list(_MOE_LAYER_FREQ),
        num_mtp_modules=1,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        routed_scaling_factor=2.0,
        sparse_attention_config=sparse_attention_config,
        architectures=["MiniMaxM3SparseForCausalLM"],
        torch_dtype="bfloat16",
    )


def _make_vl_config():
    return SimpleNamespace(
        model_type="minimax_m3_vl",
        text_config=_make_text_config(),
        vision_config=SimpleNamespace(
            hidden_size=1280,
            num_attention_heads=16,
            num_hidden_layers=32,
        ),
        torch_dtype="bfloat16",
        tie_word_embeddings=False,
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        image_token_index=200025,
        video_token_index=200026,
    )


# ---------------------------------------------------------------------------
# Shared helpers used by both CPU and CUDA tests
# ---------------------------------------------------------------------------


_DEFAULT_CHECKPOINT_PATH = f"{llm_models_root()}/MiniMax-M3"


def _checkpoint_path() -> str:
    return _DEFAULT_CHECKPOINT_PATH


def _has_cuda() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# CPU-only unit tests
# ---------------------------------------------------------------------------


def test_attention_dispatch_clips_the_piecewise_token_pad():
    """Only the live tokens reach the attention core, and the output's pad rows
    are left as the buffer supplied them."""
    seen = {}

    def capture(q, k, v, idx_q, idx_k, attn_metadata, output):
        del attn_metadata
        seen["rows"] = [None if t is None else int(t.shape[0]) for t in (q, k, v, idx_q, idx_k)]
        seen["out_rows"] = int(output.shape[0])
        output.fill_(7.0)

    attn_layer = SimpleNamespace(_dispatch_attention_backend=capture)
    # Eleven speculative decode requests of 4 query tokens, padded to 64.
    padded, live, hidden = 64, 44, 8
    q = torch.ones((padded, hidden))
    output = torch.full((padded, hidden), float("nan"))

    _dispatch_attention_over_live_tokens(
        (attn_layer),
        q,
        q,
        q,
        None,
        None,
        (SimpleNamespace(num_tokens=live)),
        output,
    )

    assert seen["rows"] == [live, live, live, None, None]
    assert seen["out_rows"] == live
    assert torch.equal(output[:live], torch.full((live, hidden), 7.0))
    assert output[live:].isnan().all()


def test_attention_dispatch_leaves_an_unpadded_step_alone():
    """No pad, so nothing to clip."""
    seen = {}

    def capture(q, k, v, idx_q, idx_k, attn_metadata, output):
        del q, k, v, idx_q, idx_k, attn_metadata
        seen["out"] = output

    output = torch.full((5, 8), float("nan"))
    _dispatch_attention_over_live_tokens(
        (SimpleNamespace(_dispatch_attention_backend=capture)),
        torch.ones((5, 8)),
        None,
        None,
        None,
        None,
        (SimpleNamespace(num_tokens=5)),
        output,
    )

    assert seen["out"].shape == (5, 8)
    assert output.isnan().all()


def test_is_minimax_m3_vl_config_detects_vl():
    assert is_minimax_m3_vl_config(_make_vl_config()) is True


def test_is_minimax_m3_vl_config_detects_text_only():
    assert is_minimax_m3_vl_config(_make_text_config()) is False


def test_is_minimax_m3_vl_config_falls_back_to_architectures():
    cfg = SimpleNamespace(
        model_type="custom",
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
    )
    assert is_minimax_m3_vl_config(cfg) is True


def test_get_text_config_returns_text_subconfig():
    vl_cfg = _make_vl_config()
    text_cfg = get_text_config(vl_cfg)
    assert text_cfg is vl_cfg.text_config
    assert text_cfg.num_hidden_layers == _NUM_HIDDEN_LAYERS


def test_get_text_config_passthrough_for_text_only():
    text_cfg = _make_text_config()
    assert get_text_config(text_cfg) is text_cfg


def test_get_text_config_propagates_dtype_when_missing():
    vl_cfg = _make_vl_config()
    vl_cfg.text_config.torch_dtype = None
    out = get_text_config(vl_cfg)
    assert out.torch_dtype == "bfloat16"


def test_get_text_config_missing_text_attribute_raises():
    bad = SimpleNamespace(model_type="minimax_m3_vl")
    with pytest.raises(ValueError, match="text_config"):
        get_text_config(bad)


def test_get_sparse_layer_ids_splits_dense_and_sparse():
    dense, sparse = get_sparse_layer_ids(_make_text_config())
    assert dense == [0, 1, 2]
    assert sparse == [3, 4, 5, 6]


def test_get_sparse_layer_ids_falls_back_when_disabled():
    cfg = _make_text_config()
    cfg.sparse_attention_config["use_sparse_attention"] = False
    dense, sparse = get_sparse_layer_ids(cfg)
    assert dense == list(range(_NUM_HIDDEN_LAYERS))
    assert sparse == []


def test_get_sparse_layer_ids_falls_back_without_config():
    cfg = _make_text_config()
    cfg.sparse_attention_config = None
    dense, sparse = get_sparse_layer_ids(cfg)
    assert dense == list(range(_NUM_HIDDEN_LAYERS))
    assert sparse == []


def test_get_sparse_layer_ids_length_mismatch_raises():
    cfg = _make_text_config()
    cfg.sparse_attention_config["sparse_attention_freq"] = [0] * (_NUM_HIDDEN_LAYERS + 1)
    with pytest.raises(ValueError, match="sparse_attention_freq length"):
        get_sparse_layer_ids(cfg)


def test_get_sparse_disable_index_value_layer_ids_matches_sparse():
    ids = get_sparse_disable_index_value_layer_ids(_make_text_config())
    assert ids == [3, 4, 5, 6]


def test_get_sparse_disable_index_value_no_config():
    cfg = _make_text_config()
    cfg.sparse_attention_config = None
    assert get_sparse_disable_index_value_layer_ids(cfg) == []


def test_get_moe_layer_ids_splits_dense_and_moe():
    dense, moe = get_moe_layer_ids(_make_text_config())
    assert dense == [0, 1, 2]
    assert moe == [3, 4, 5, 6]


def test_get_moe_layer_ids_all_moe_without_freq():
    cfg = _make_text_config()
    cfg.moe_layer_freq = None
    dense, moe = get_moe_layer_ids(cfg)
    assert dense == []
    assert moe == list(range(_NUM_HIDDEN_LAYERS))


def test_get_moe_layer_ids_length_mismatch_raises():
    cfg = _make_text_config()
    cfg.moe_layer_freq = [0] * (_NUM_HIDDEN_LAYERS - 1)
    with pytest.raises(ValueError, match="moe_layer_freq length"):
        get_moe_layer_ids(cfg)


# ---------------------------------------------------------------------------
# Compressed-tensors NVFP4 MoE packaging of the MiniMax M3 architecture
# ---------------------------------------------------------------------------


def _make_packaged_text_config() -> SimpleNamespace:
    """The trimmed text config as the compressed-tensors package declares it.

    Every attention layer is sparse and K-only while layers 0-2 keep a dense
    MLP; rope_theta 1e7, 1M positions, no MTP module and no text model_type.
    """
    cfg = _make_text_config()
    cfg.sparse_attention_config["sparse_attention_freq"] = [1] * _NUM_HIDDEN_LAYERS
    cfg.sparse_attention_config["sparse_disable_index_value"] = [1] * _NUM_HIDDEN_LAYERS
    cfg.rope_theta = 10000000
    cfg.max_position_embeddings = 1048576
    cfg.num_mtp_modules = 0
    del cfg.model_type
    return cfg


def _packaged_vl_config(
    text_config_as_dict: bool = False, **quant_overrides: Any
) -> SimpleNamespace:
    quantization_config = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "group_size": 16,
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": [
            "lm_head",
            "model.embed_tokens",
            "vision_tower",
            "multi_modal_projector",
            "patch_merge_mlp",
        ]
        + [
            f"language_model.model.layers.{i}.block_sparse_moe.gate"
            for i in range(3, _NUM_HIDDEN_LAYERS)
        ],
    }
    quantization_config.update(quant_overrides)
    text_config = _make_packaged_text_config()
    cfg = _make_vl_config()
    cfg.text_config = dict(vars(text_config)) if text_config_as_dict else text_config
    cfg.quantization_config = quantization_config
    return cfg


def _expand_packaged_quant_config(
    pretrained_config: SimpleNamespace,
) -> Tuple[QuantConfig, Optional[dict[str, QuantConfig]]]:
    """Parse the inline config as from_pretrained does, then apply the M3 hook."""
    quant_config, layer_quant_config = ModelConfig.load_hf_quant_config(
        pretrained_config.quantization_config, "CUTLASS"
    )
    assert quant_config.quant_algo == QuantAlgo.MXFP8
    assert layer_quant_config is None
    return ModelConfig._set_minimax_m3_layer_quant_config(
        pretrained_config, quant_config, layer_quant_config
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("text_config_as_dict", [False, True])
def test_packaged_moe_config_expands_to_mixed_precision(text_config_as_dict: bool) -> None:
    cfg = _packaged_vl_config(text_config_as_dict)
    # An ignored layer gets no entry and is excluded; its neighbours are unaffected.
    cfg.quantization_config["ignored_layers"].append(
        "language_model.model.layers.4.self_attn.o_proj"
    )
    quant_config, layer_quant_config = _expand_packaged_quant_config(cfg)

    assert quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert quant_config.is_module_excluded_from_quantization("model.layers.4.self_attn.o_proj")
    assert "model.layers.3.block_sparse_moe.gate" in quant_config.exclude_modules
    assert not any(name.startswith("language_model.") for name in quant_config.exclude_modules)
    assert quant_config.is_module_excluded_from_quantization("lm_head")

    expected = {}
    for layer in range(_NUM_HIDDEN_LAYERS):
        prefix = f"model.layers.{layer}"
        names = [
            f"{prefix}.self_attn.{proj}"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "index_q_proj", "index_k_proj")
        ]
        if _MOE_LAYER_FREQ[layer]:
            names += [
                f"{prefix}.block_sparse_moe.shared_experts.{proj}"
                for proj in ("gate_proj", "up_proj", "down_proj")
            ]
            expected[f"{prefix}.block_sparse_moe.experts"] = (QuantAlgo.NVFP4, 16)
        else:
            names += [f"{prefix}.mlp.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")]
        expected.update({name: (QuantAlgo.MXFP8, 32) for name in names})
    del expected["model.layers.4.self_attn.o_proj"]
    assert {k: (v.quant_algo, v.group_size) for k, v in layer_quant_config.items()} == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [
        {"moe_quant_algo": "MXFP4"},
        {"moe_quant_format": "float-quantized"},
        {"group_size": 32},
        {"group_size": None},
        {"moe_quant_format": None},
        {"moe_quant_algo": None},
    ],
)
def test_packaged_moe_config_rejects_unsupported_expert_recipes(
    overrides: dict[str, str | int | None],
) -> None:
    with pytest.raises(ValueError, match="routed-expert packaging"):
        _expand_packaged_quant_config(_packaged_vl_config(**overrides))


@pytest.mark.cpu_only
def test_packaged_moe_config_rejects_a_quantized_head() -> None:
    cfg = _packaged_vl_config()
    cfg.quantization_config["ignored_layers"].remove("lm_head")
    with pytest.raises(ValueError, match="must exclude lm_head"):
        _expand_packaged_quant_config(cfg)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "module",
    ["self_attn.q_proj", "mlp.gate_proj", "block_sparse_moe.shared_experts.up_proj"],
)
def test_packaged_moe_config_rejects_partly_excluded_fused_projections(module: str) -> None:
    layer = 1 if module.startswith("mlp.") else 4
    cfg = _packaged_vl_config()
    cfg.quantization_config["ignored_layers"].append(
        f"language_model.model.layers.{layer}.{module}"
    )
    with pytest.raises(ValueError, match="all or none of the fused projections"):
        _expand_packaged_quant_config(cfg)


@pytest.mark.cpu_only
def test_uniform_mxfp8_and_bf16_configs_are_unchanged() -> None:
    cfg = _packaged_vl_config()
    for key in ("moe_quant_algo", "moe_quant_format", "group_size"):
        del cfg.quantization_config[key]
    quant_config, _ = ModelConfig.load_hf_quant_config(cfg.quantization_config, "CUTLASS")
    result = ModelConfig._set_minimax_m3_layer_quant_config(cfg, quant_config, None)
    assert result[0] is quant_config and result[1] is None

    no_quant = QuantConfig()
    result = ModelConfig._set_minimax_m3_layer_quant_config(_make_vl_config(), no_quant, None)
    assert result[0] is no_quant and result[1] is None


@pytest.mark.cpu_only
def test_modelopt_mixed_precision_map_is_normalized() -> None:
    base_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    expert_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    global_config = QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION)
    layer_map = {
        "language_model.model.layers.0.self_attn.o_proj": base_config,
        "language_model.model.layers.3.block_sparse_moe.experts.0.w1": expert_config,
    }
    quant_config, out = ModelConfig._set_minimax_m3_layer_quant_config(
        _make_vl_config(), global_config, layer_map
    )
    assert quant_config is global_config
    assert out["model.layers.0.self_attn.o_proj"] is base_config
    assert out["model.layers.3.block_sparse_moe.experts.0.w1"] is expert_config
    assert not any(key.startswith("language_model.") for key in out)
    for layer in range(_NUM_HIDDEN_LAYERS):
        key = f"model.layers.{layer}.block_sparse_moe.experts"
        if _MOE_LAYER_FREQ[layer]:
            assert (out[key].quant_algo, out[key].group_size) == (QuantAlgo.NVFP4, 16)
        else:
            assert key not in out


# ---------------------------------------------------------------------------
# attention module transforms
# ---------------------------------------------------------------------------
#
# These tests construct :class:`MiniMaxM3Attention` with a tiny synthetic
# geometry and ``skip_create_weights_in_init=True`` so the Linear modules
# exist (with ``.in_features`` / ``.out_features`` set) but no weights are
# allocated. The base :class:`Attention` constructor reaches into CUDA-only
# paths (e.g. backend selection), so the tests run under
# ``pytest.mark.gpu`` + ``skipif(not _has_cuda())``. Geometry is bounded to
# a few KB.
#
# Coverage:
#  * Dense / sparse attention construction shapes match the configured
#    head_dim, head counts, and sparse index branch dimensions.
#  * Partial RoPE only rotates ``rotary_dim`` of ``head_dim`` channels.
#  * Per-head Gemma Q/K RMSNorm: q_norm / k_norm are RMSNorm with
#    ``use_gemma=True`` and ``hidden_size=head_dim``; the
#    :meth:`apply_qk_norm` reshape matches an independent hand-written
#    reference.
#  * Sparse index branch: KV-group-sharded index_qk_proj with
#    output [idx_q | idx_k] = num_index_heads * sparse_index_dim + sparse_index_dim
#    (idx_k is one K per token).
#  * Dense layers do not expose any index branch attributes (negative
#    control).


def _make_attention_test_config():
    """Return ``(text_config, ModelConfig)`` for the attention tests.

    Geometry is a scaled-down M3-shaped config: hidden_size=128, head_dim=32,
    num_heads=4, num_kv_heads=2, num_index_heads=2, sparse_index_dim=32,
    rotary_dim=16 (= head_dim * 0.5 — partial RoPE), 1 dense + 3 sparse
    layers. With ``skip_create_weights_in_init=True`` no Linear weight
    tensors are allocated, only metadata.
    """
    n_layers = 4
    sparse_cfg = {
        "use_sparse_attention": True,
        "sparse_index_dim": 32,
        "sparse_num_index_heads": 2,
        "sparse_topk_blocks": 4,
        "sparse_block_size": 16,
        "sparse_init_block": 0,
        "sparse_local_block": 1,
        "sparse_score_type": "max",
        "sparse_disable_index_value": [0, 1, 1, 1],
        "sparse_attention_freq": [0, 1, 1, 1],
    }
    text_cfg = _wrap_dict_as_config(
        {
            "hidden_size": 128,
            "intermediate_size": 64,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 256,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": True,
            "rope_theta": 10000.0,
            "rotary_dim": 16,
            "partial_rotary_factor": 0.5,
            "qk_norm_type": "per_head",
            "use_qk_norm": True,
            "sparse_attention_config": sparse_cfg,
            "torch_dtype": torch.bfloat16,
        }
    )
    model_cfg = ModelConfig(
        pretrained_config=text_cfg,
        mapping=Mapping(),
        skip_create_weights_in_init=True,
    )
    return text_cfg, model_cfg


def _per_head_gemma_rms_norm_reference(x, weight, eps):
    """Hand-written reference for per-head Gemma RMSNorm.

    Matches :class:`RMSNorm.forward` with ``use_gemma=True``,
    ``residual=None``, ``is_nvfp4=False``: cast to float32 to compute
    variance, normalise, cast back to input dtype, then scale by
    ``(weight + 1)``. The per-head structure comes from reshaping the
    input to ``(-1, head_dim)`` before applying this function.
    """
    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    x_norm = (x_f32 * torch.rsqrt(variance + eps)).to(input_dtype)
    return (weight + 1.0) * x_norm


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_dense_construction_matches_config():
    """Dense layer's QKV/O projection and per-head Q/K norm match config."""
    text_cfg, model_cfg = _make_attention_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
        disable_index_value=False,
    )

    head_dim = int(text_cfg.head_dim)
    num_heads = int(text_cfg.num_attention_heads)
    num_kv = int(text_cfg.num_key_value_heads)
    hidden = int(text_cfg.hidden_size)

    # Q/K/V projection (fused into qkv_proj).
    assert attn.num_heads == num_heads
    assert attn.num_key_value_heads == num_kv
    assert attn.head_dim == head_dim
    assert attn.head_dim_value == head_dim
    assert attn.q_size == num_heads * head_dim
    assert attn.kv_size == num_kv * head_dim
    assert attn.qkv_proj.in_features == hidden
    # With tp_size=1, out_features == q_size + 2 * kv_size.
    assert attn.qkv_proj.out_features == num_heads * head_dim + 2 * num_kv * head_dim

    # Output projection.
    assert attn.o_proj.in_features == num_heads * head_dim
    assert attn.o_proj.out_features == hidden

    # Per-head Gemma Q/K RMSNorm.
    assert attn.use_gemma_norm is True
    assert attn.qk_norm_type == "per_head"
    assert attn.q_norm.use_gemma is True
    assert attn.k_norm.use_gemma is True
    assert tuple(attn.q_norm.weight.shape) == (head_dim,)
    assert tuple(attn.k_norm.weight.shape) == (head_dim,)

    # Dense layers must not expose any index-branch attributes.
    assert attn.is_sparse_attention_layer is False
    for name in (
        "index_q_proj",
        "index_k_proj",
        "index_qk_proj",
        "index_q_norm",
        "index_k_norm",
    ):
        assert not hasattr(attn, name), f"dense layer should not declare {name!r}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_partial_rope_dim_is_rotary_dim():
    """Partial RoPE rotates only ``rotary_dim`` of ``head_dim`` channels."""
    text_cfg, model_cfg = _make_attention_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
    )
    rotary_dim = int(text_cfg.rotary_dim)
    head_dim = int(text_cfg.head_dim)
    assert attn.pos_embd_params is not None
    assert attn.pos_embd_params.rope.dim == rotary_dim
    assert attn.pos_embd_params.rope.dim < head_dim, (
        f"partial RoPE expects rope.dim < head_dim, got {attn.pos_embd_params.rope.dim} >= {head_dim}"
    )
    # The base Attention class also stores the rotary embedding when
    # ``rope_fusion=False``; M3 sets ``rope_fusion=False`` explicitly.
    assert attn.rope_fusion is False
    assert attn.rotary_emb is not None


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_apply_qk_norm_matches_reference():
    """Verify ``apply_qk_norm`` does per-head Gemma RMSNorm and reshape-back."""
    text_cfg, model_cfg = _make_attention_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
    )
    head_dim = int(text_cfg.head_dim)
    eps = float(text_cfg.rms_norm_eps)

    # Set non-zero norm weights so the test catches any reshape /
    # weight-broadcast bugs (zero weights would mask many errors).
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q_weight = torch.randn(head_dim, dtype=dtype, device=device) * 0.2
    k_weight = torch.randn(head_dim, dtype=dtype, device=device) * 0.2
    attn.q_norm.weight = torch.nn.Parameter(q_weight)
    attn.k_norm.weight = torch.nn.Parameter(k_weight)

    seq = 3
    q = torch.randn(seq, attn.q_size, dtype=dtype, device=device)
    k = torch.randn(seq, attn.kv_size, dtype=dtype, device=device)

    q_out, k_out = attn.apply_qk_norm(q, k)
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape

    # Hand-written reference: per-head reshape -> Gemma RMSNorm ->
    # reshape back. Identical computation, independent code path.
    q_ref = _per_head_gemma_rms_norm_reference(q.reshape(-1, head_dim), q_weight, eps).reshape(
        q.shape
    )
    k_ref = _per_head_gemma_rms_norm_reference(k.reshape(-1, head_dim), k_weight, eps).reshape(
        k.shape
    )

    # BF16 + possible flashinfer kernel: use a looser tolerance.
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_sparse_construction_matches_config():
    """Sparse layer adds the index branch with the fused index projection.

    * At TP1, index_qk_proj retains all index heads, out =
      num_index_heads * sparse_index_dim (idx_q) + sparse_index_dim (idx_k),
      where idx_k is one replicated K per token.
    * index_q_norm / index_k_norm are per-head Gemma RMSNorm of width
      sparse_index_dim.
    """
    text_cfg, model_cfg = _make_attention_test_config()
    sparse_cfg = text_cfg.sparse_attention_config
    num_index_heads = int(sparse_cfg["sparse_num_index_heads"])
    sparse_index_dim = int(sparse_cfg["sparse_index_dim"])
    hidden = int(text_cfg.hidden_size)

    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )
    assert attn.is_sparse_attention_layer is True
    assert attn.disable_index_value is True

    # Explicit shard ranges retain whole index heads and replicate index-K.
    assert attn.index_q_size == num_index_heads * sparse_index_dim
    assert attn.index_k_size == sparse_index_dim
    assert attn.index_qk_proj.in_features == hidden
    assert attn.index_qk_proj.out_features == num_index_heads * sparse_index_dim + sparse_index_dim
    assert attn.index_qk_proj.tp_mode == modeling_minimaxm3.TensorParallelMode.COLUMN
    # Only the fused projection exists.
    assert not hasattr(attn, "index_q_proj")
    assert not hasattr(attn, "index_k_proj")

    # Per-head Gemma RMSNorm of width sparse_index_dim.
    assert attn.index_q_norm.use_gemma is True
    assert attn.index_k_norm.use_gemma is True
    assert tuple(attn.index_q_norm.weight.shape) == (sparse_index_dim,)
    assert tuple(attn.index_k_norm.weight.shape) == (sparse_index_dim,)

    # The sparse forward path now dispatches through the MiniMax-M3
    # sparse algorithm. Calling forward without metadata must raise a
    # clear RuntimeError pointing at the missing kv_cache_manager
    # (rather than silently returning garbage or crashing inside the
    # algorithm).
    try:
        attn.forward()
    except RuntimeError as e:
        msg = str(e)
        assert "attn_metadata" in msg or "kv_cache_manager" in msg, msg
    else:  # pragma: no cover
        raise AssertionError("sparse forward must raise RuntimeError when attn_metadata is None")


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_minimax_m3_five_way_projection_shard_geometry(tp_size: int) -> None:
    shard_geometry = MiniMaxM3QKVIndexerLinear._shard_geometry
    for tp_rank in range(tp_size):
        module = SimpleNamespace(
            tp_size=tp_size, tp_rank=tp_rank, total_num_kv_heads=4, total_num_index_heads=4
        )
        kv_world = min(tp_size, 4)
        kv_rank = tp_rank // max(tp_size // 4, 1)
        assert shard_geometry(
            (module),
            "q",
        ) == (tp_size, tp_rank)
        assert shard_geometry(
            (module),
            "k",
        ) == (kv_world, kv_rank)
        assert shard_geometry(
            (module),
            "v",
        ) == (kv_world, kv_rank)
        assert shard_geometry(
            (module),
            "index_q",
        ) == (kv_world, kv_rank)
        assert shard_geometry(
            (module),
            "index_k",
        ) == (1, 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_minimax_m3_five_way_projection_shards_index_rows(monkeypatch, tp_size: int) -> None:
    def init_linear(self, in_features, out_features, **kwargs) -> None:
        nn.Module.__init__(self)
        self.tp_size = kwargs["mapping"].tp_size
        self.tp_rank = kwargs["mapping"].tp_rank
        self.tp_mode = kwargs["tensor_parallel_mode"]
        self.weights_loading_config = kwargs["weights_loading_config"]
        self.out_features = out_features // self.tp_size

    monkeypatch.setattr(modeling_minimaxm3.Linear, "__init__", init_linear)
    # Exercise the real checkpoint loader on CPU; only its destination device
    # is substituted, leaving the TP slicing and five-way packing intact.
    load_weight_shard = modeling_minimaxm3.load_weight_shard

    def load_cpu_shard(weight, world_size, rank, mode, *, device):
        return load_weight_shard(weight, world_size, rank, mode, device=torch.device("cpu"))

    monkeypatch.setattr(modeling_minimaxm3, "load_weight_shard", load_cpu_shard)
    for tp_rank in range(tp_size):
        projection = MiniMaxM3QKVIndexerLinear(
            hidden_size=2,
            head_dim=128,
            total_num_heads=64,
            total_num_kv_heads=4,
            total_num_index_heads=4,
            index_head_dim=128,
            dtype=torch.bfloat16,
            mapping=SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank),
            quant_config=None,
            skip_create_weights_in_init=True,
            force_dynamic_quantization=False,
            disable_deep_gemm=False,
            use_custom_cublas_mm=False,
            use_cute_dsl_bf16_gemm=False,
            use_cute_dsl_blockscaling_mm=False,
        )
        kv_heads = max(4 // tp_size, 1)
        assert projection.local_output_sizes == (
            64 // tp_size * 128,
            kv_heads * 128,
            kv_heads * 128,
            kv_heads * 128,
            128,
        )
        assert projection.local_num_index_heads == kv_heads
        assert projection.out_features == sum(projection.local_output_sizes)
        shards = {
            name: {"weight": torch.arange(heads * 128 * 2).reshape(heads * 128, 2)}
            for name, heads in zip(projection._SHARD_NAMES, (64, 4, 4, 4, 1), strict=True)
        }
        loaded = []
        shards["k"]["k_scale"] = torch.tensor(0.5)
        shards["v"]["v_scale"] = torch.tensor(0.25)
        projection.load_weights = loaded.extend
        projection.load_five_way_weights(shards)
        torch.testing.assert_close(loaded[0]["k_scale"], shards["k"]["k_scale"])
        torch.testing.assert_close(loaded[0]["v_scale"], shards["v"]["v_scale"])
        packed = loaded[0]["weight"].split(projection.local_output_sizes)
        torch.testing.assert_close(packed[4], shards["index_k"]["weight"])
        kv_rank = tp_rank // max(tp_size // 4, 1)
        torch.testing.assert_close(
            packed[3], shards["index_q"]["weight"].chunk(min(tp_size, 4))[kv_rank]
        )
        torch.testing.assert_close(packed[1], shards["k"]["weight"].chunk(min(tp_size, 4))[kv_rank])
        assert projection.tp_size == tp_size and projection.tp_rank == tp_rank


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("num_index_heads", [4, 8])
def test_minimax_m3_index_tp_matches_unsharded_reference(
    tp_size: int, attention_dp: bool, num_index_heads: int
) -> None:
    """Checkpoint row ownership and selected blocks must be TP invariant."""
    generator = torch.Generator().manual_seed(2718)
    head_dim, hidden_dim, global_kv_heads = 2, 8, 4
    q_weight = torch.randn(num_index_heads * head_dim, hidden_dim, generator=generator)
    k_weight = torch.randn(head_dim, hidden_dim, generator=generator)
    hidden = torch.randn(5, hidden_dim, generator=generator)
    key_hidden = torch.randn(11, 3, hidden_dim, generator=generator)
    global_q = torch.nn.functional.linear(hidden, q_weight).reshape(5, num_index_heads, head_dim)
    keys = torch.nn.functional.linear(key_hidden, k_weight)
    global_scores = torch.einsum("thd,bkd->hbkt", global_q, keys).amax(dim=2)
    params = MiniMaxM3SparseParams(num_index_heads=num_index_heads, global_num_kv_heads=4)
    reference_cfg = MiniMaxM3SparseConfig.from_sparse_params(
        params, num_q_heads=64, num_kv_heads=4, head_dim=head_dim
    )
    reference_scores = _group_max_reduce(global_scores, reference_cfg)
    metadata = MiniMaxM3SparseMetadataParams(
        global_num_q_heads=64, global_num_kv_heads=4, num_index_heads=num_index_heads
    )
    effective_tp = 1 if attention_dp else tp_size
    local_kv_heads = max(global_kv_heads // effective_tp, 1)
    for rank in range(tp_size):
        mapping = SimpleNamespace(tp_size=tp_size, tp_rank=rank, enable_attention_dp=attention_dp)
        start, end = index_head_range(num_index_heads, global_kv_heads, mapping)
        kv_start = 0 if attention_dp else rank // max(tp_size // 4, 1) * local_kv_heads
        assert (start, end) == (
            kv_start * (num_index_heads // 4),
            (kv_start + local_kv_heads) * (num_index_heads // 4),
        )
        assert metadata.sharded_index_head_count(mapping) == end - start

        # Exercise Linear's real per-shard loader, as used by index_qk_proj:
        # index-Q uses the KV group's rows; index-K always uses all its rows.
        projection = object.__new__(modeling_minimaxm3.Linear)
        nn.Module.__init__(projection)
        projection.tp_size = effective_tp
        projection.tp_rank = 0 if attention_dp else rank
        projection.tp_mode = modeling_minimaxm3.TensorParallelMode.COLUMN
        projection.tp_sharding = {"gate": (start * head_dim, end * head_dim), "up": (0, head_dim)}
        projection.weights_loading_config = modeling_minimaxm3.WeightsLoadingConfig(
            weight_mode=modeling_minimaxm3.WeightMode.FUSED_GATE_UP_LINEAR
        )
        local_q_weight = projection.load_shard({"weight": q_weight}, "weight", name="gate")
        local_k_weight = projection.load_shard({"weight": k_weight}, "weight", name="up")
        assert (
            projection.calculate_local_out_features((num_index_heads + 1) * head_dim)
            == (end - start + 1) * head_dim
        )
        torch.testing.assert_close(local_k_weight, k_weight)
        local_q = torch.nn.functional.linear(hidden, local_q_weight).reshape(
            5, end - start, head_dim
        )
        torch.testing.assert_close(local_q, global_q[:, start:end])
        local_scores = torch.einsum("thd,bkd->hbkt", local_q, keys).amax(dim=2)
        local_cfg = MiniMaxM3SparseConfig.from_sparse_params(
            params, num_q_heads=64 // effective_tp, num_kv_heads=local_kv_heads, head_dim=head_dim
        )
        assert local_cfg.num_index_heads == end - start
        grouped_scores = _group_max_reduce(local_scores, local_cfg)
        expected = reference_scores[kv_start : kv_start + local_kv_heads]
        torch.testing.assert_close(grouped_scores, expected)
        torch.testing.assert_close(
            grouped_scores.topk(3, dim=1).indices, expected.topk(3, dim=1).indices
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_index_heads,num_kv_heads,tp_size", [(0, 4, 1), (6, 4, 2), (4, 4, 3), (4, 0, 2)]
)
def test_minimax_m3_index_head_range_rejects_invalid_geometry(
    num_index_heads: int, num_kv_heads: int, tp_size: int
) -> None:
    with pytest.raises(ValueError):
        index_head_range(
            num_index_heads,
            num_kv_heads,
            SimpleNamespace(tp_size=tp_size, tp_rank=0, enable_attention_dp=False),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("attention_dp", [False, True])
def test_minimax_m3_unfused_index_projection_tp_construction(
    tp_size: int, attention_dp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the model wires Linear's shard overrides to effective attention TP."""
    import tensorrt_llm._torch.distributed as distributed

    # Simulate each rank on one GPU without creating distributed workspaces.
    # No forward runs here; projection construction and shard sizing stay real.
    monkeypatch.setattr(
        distributed,
        "AllReduce",
        (lambda **_kwargs: nn.Identity()),
    )
    for rank in range(tp_size):
        text_cfg, model_cfg = _make_attention_test_config()
        text_cfg.hidden_size = 256
        text_cfg.num_attention_heads = 8
        text_cfg.num_key_value_heads = 4
        text_cfg.sparse_attention_config["sparse_num_index_heads"] = 4
        model_cfg.mapping = Mapping(
            world_size=tp_size, rank=rank, tp_size=tp_size, enable_attention_dp=attention_dp
        )
        attn = MiniMaxM3Attention(
            model_config=model_cfg,
            layer_idx=3,
            is_sparse_attention_layer=True,
            disable_index_value=True,
        )
        kv_heads = 4 if attention_dp else max(4 // tp_size, 1)
        kv_start = 0 if attention_dp else rank // max(tp_size // 4, 1) * kv_heads
        assert attn.sparse_num_index_heads == kv_heads
        assert attn.index_qk_proj.out_features == (kv_heads + 1) * 32
        assert attn.index_qk_proj.tp_sharding == {
            "gate": (kv_start * 32, (kv_start + kv_heads) * 32),
            "up": (0, 32),
        }
        assert attn.index_qk_proj.mapping == attn.qkv_proj.mapping


@pytest.mark.cpu_only
def test_minimax_m3_five_way_loader_returns_exact_generic_skip() -> None:
    projection = object.__new__(MiniMaxM3QKVIndexerLinear)
    nn.Module.__init__(projection)
    captured = {}
    projection.load_five_way_weights = lambda shards: captured.update(shards)

    model = nn.Module()
    model.sparse = nn.Module()
    model.sparse.qkv_proj = projection
    weights = {
        f"sparse.{name}_proj.weight": torch.empty(1)
        for name in ("q", "k", "v", "index_q", "index_k")
    }

    loaded_modules = _load_qkv_index_proj_weights(model, weights)

    assert loaded_modules == ["sparse.qkv_proj"]
    assert set(captured) == {"q", "k", "v", "index_q", "index_k"}
    assert all(set(shard) == {"weight"} for shard in captured.values())
    assert weights == {}

    mapper = MiniMaxM3HfWeightMapper()
    mapper.add_skip_modules(loaded_modules)
    mapper._model = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=False))
    assert mapper.should_skip_module("sparse.qkv_proj")
    assert not mapper.should_skip_module("dense.qkv_proj")


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_apply_index_qk_norm_matches_reference():
    """Sparse index per-head Gemma QK norm matches the hand-written reference.

    ``apply_index_qk_norm`` reshapes ``idx_q`` (``num_index_heads`` heads)
    and ``idx_k`` (1 replicated head) to ``(-1, sparse_index_dim)`` rows,
    applies the per-head Gemma RMSNorm, and reshapes back. The test sets
    non-zero norm weights, drives synthetic input, and compares against
    the same pure-torch reference used for the main Q/K norm.
    """
    text_cfg, model_cfg = _make_attention_test_config()
    sparse_cfg = text_cfg.sparse_attention_config
    num_index_heads = int(sparse_cfg["sparse_num_index_heads"])
    sparse_index_dim = int(sparse_cfg["sparse_index_dim"])

    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )

    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eps = float(text_cfg.rms_norm_eps)
    iq_weight = torch.randn(sparse_index_dim, dtype=dtype, device=device) * 0.3
    ik_weight = torch.randn(sparse_index_dim, dtype=dtype, device=device) * 0.3
    attn.index_q_norm.weight = torch.nn.Parameter(iq_weight)
    attn.index_k_norm.weight = torch.nn.Parameter(ik_weight)

    seq = 5
    idx_q = torch.randn(seq, num_index_heads * sparse_index_dim, dtype=dtype, device=device)
    idx_k = torch.randn(seq, sparse_index_dim, dtype=dtype, device=device)
    iq_out, ik_out = attn.apply_index_qk_norm(idx_q, idx_k)
    assert iq_out.shape == idx_q.shape
    assert ik_out.shape == idx_k.shape

    iq_ref = _per_head_gemma_rms_norm_reference(
        idx_q.reshape(-1, sparse_index_dim), iq_weight, eps
    ).reshape(idx_q.shape)
    ik_ref = _per_head_gemma_rms_norm_reference(
        idx_k.reshape(-1, sparse_index_dim), ik_weight, eps
    ).reshape(idx_k.shape)

    torch.testing.assert_close(iq_out, iq_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ik_out, ik_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_dense_apply_index_qk_norm_raises():
    """Dense layers must reject ``apply_index_qk_norm`` calls."""
    _, model_cfg = _make_attention_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
    )
    idx_q = torch.zeros(2, 64, dtype=torch.bfloat16, device="cuda")
    idx_k = torch.zeros(2, 32, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="only valid on sparse attention layers"):
        attn.apply_index_qk_norm(idx_q, idx_k)


def _make_fused_qk_norm_rope_test_config():
    """Return (text_config, ModelConfig) with a kernel-supported head_dim.

    fused_qk_norm_rope only compiles for head_dim in {64, 128, 256}, so the
    head_dim=32 config from _make_attention_test_config cannot drive the fused
    path. This variant keeps the real M3 head_dim=128, sparse_index_dim=128 and
    rotary_dim=64 geometry with few heads so the tensors stay small.
    """
    n_layers = 4
    sparse_cfg = {
        "use_sparse_attention": True,
        "sparse_index_dim": 128,
        "sparse_num_index_heads": 2,
        "sparse_topk_blocks": 4,
        "sparse_block_size": 16,
        "sparse_init_block": 0,
        "sparse_local_block": 1,
        "sparse_score_type": "max",
        "sparse_disable_index_value": [0, 1, 1, 1],
        "sparse_attention_freq": [0, 1, 1, 1],
    }
    text_cfg = _wrap_dict_as_config(
        {
            "hidden_size": 512,
            "intermediate_size": 128,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 256,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": True,
            "rope_theta": 5000000.0,
            "rotary_dim": 64,
            "partial_rotary_factor": 0.5,
            "qk_norm_type": "per_head",
            "use_qk_norm": True,
            "sparse_attention_config": sparse_cfg,
            "torch_dtype": torch.bfloat16,
        }
    )
    model_cfg = ModelConfig(
        pretrained_config=text_cfg,
        mapping=Mapping(),
        skip_create_weights_in_init=True,
    )
    return text_cfg, model_cfg


def _make_horizontal_producer_layer(
    kv_dtype: str,
) -> tuple[MiniMaxM3Attention, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a sparse layer wired for the horizontal producer, plus its paged caches.

    Returns the layer and zeroed two-page main, index-K and NVFP4 scale caches
    in the HND layouts the producer accepts for ``kv_dtype``.
    """
    _, model_cfg = _make_fused_qk_norm_rope_test_config()
    layer = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )
    backend = object.__new__(MiniMaxM3MsaSparseAttention)
    backend.indexer_kv_dtype = "fp8"
    layer.attn = backend
    layer.enable_fused_qkv_index_projection = True
    layer.main_kv_is_fp8 = kv_dtype == "fp8"
    layer.main_kv_is_nvfp4 = kv_dtype == "nvfp4"
    layer.qkv_proj = nn.Identity()
    layer.qkv_proj.register_buffer("inv_kv_scales", torch.tensor([1.0, 0.75, 1.25], device="cuda"))
    torch.manual_seed(7)
    for norm in (layer.q_norm, layer.k_norm, layer.index_q_norm, layer.index_k_norm):
        norm.weight = nn.Parameter(torch.randn(128, dtype=torch.bfloat16, device="cuda") * 0.1)
    nvfp4 = kv_dtype == "nvfp4"
    main = torch.zeros(
        (2, 2, 2, 128, 64 if nvfp4 else 128),
        dtype=torch.uint8 if nvfp4 else torch.float8_e4m3fn,
        device="cuda",
    )
    index = torch.zeros((2, 1, 128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.zeros((2, 2, 2, 128, 8), dtype=torch.uint8, device="cuda")
    return layer, main, index, scales


def _count_plan_resolutions(
    monkeypatch: pytest.MonkeyPatch, layer: MiniMaxM3Attention
) -> list[int]:
    """Spy on the layer's producer-plan validation; returns a one-element call counter."""
    calls = [0]
    resolve = layer._resolve_fused_producer_plan

    def counting_resolve(*args: object, **kwargs: object) -> object:
        """Count the call and delegate to the real validation."""
        calls[0] += 1
        return resolve(*args, **kwargs)

    monkeypatch.setattr(layer, "_resolve_fused_producer_plan", counting_resolve)
    return calls


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
@torch.inference_mode()
def test_horizontal_producer_explicit_caches_match_manager(
    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
) -> None:
    """Exercise real producer dispatch and replay the PCG custom op.

    An offloaded layer runs the same producer into its sparse cache arenas and
    returns the resident layer's Q and index-Q.
    """
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MiniMax-M3 MSA requires SM100 or SM103")
    layer, main, index, scales = _make_horizontal_producer_layer(kv_dtype)
    packed = torch.randn((4, 11 * 128), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(4, dtype=torch.int32, device="cuda")
    slots = torch.tensor([0, 129, -1, -1], dtype=torch.int32, device="cuda")
    nvfp4 = kv_dtype == "nvfp4"
    manager = create_autospec(MiniMaxM3KVCacheManagerV2, instance=True, spec_set=True)
    manager.is_nvfp4_layer.return_value = nvfp4
    manager.get_buffers.return_value = main
    manager.get_block_scale_buffers.return_value = scales
    metadata = Mock(
        spec_set=MiniMaxM3MsaSparseAttentionMetadata,
        kv_cache_manager=manager,
        msa_out_cache_loc=slots,
        sparse_offload_state=None,
    )
    metadata.msa_idx_k_cache.return_value = index

    def snapshot(outputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        return tuple(t.view(torch.uint8).clone() for t in (*outputs, main, index, scales))

    expected_outputs = layer._fused_fp8_qkv_indexer_norm_rope_kv_insert(packed, positions, metadata)
    assert expected_outputs is not None
    expected = snapshot(expected_outputs)
    for cache in (main, index, scales):
        cache.zero_()
    explicit_scales = scales if nvfp4 else None
    outputs = layer._fused_fp8_qkv_indexer_norm_rope_kv_insert(
        packed, positions, metadata, cache_tensors=(main, index, explicit_scales, slots)
    )
    assert outputs is not None
    for actual, reference in zip(snapshot(outputs), expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    manager.get_buffers.assert_called_once_with(3, kv_layout="HND")
    assert manager.get_block_scale_buffers.call_count == int(nvfp4)
    metadata.msa_idx_k_cache.assert_called_once_with(3)

    monkeypatch.setattr(
        modeling_minimaxm3,
        "_extract_minimax_m3_attention_extra_attrs",
        (lambda _: (metadata, layer)),
    )
    op = torch.ops.trtllm.minimax_m3_fused_sparse_qkv_producer
    args = (packed, positions, main, index, explicit_scales, slots, "3")
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_outputs = op(*args)
    packed.mul_(-0.5)
    for cache in (main, index, scales):
        cache.zero_()
    graph.replay()
    replay = snapshot(replay_outputs)
    for cache in (main, index, scales):
        cache.zero_()
    eager = snapshot(op(*args))
    for actual, reference in zip(replay, eager):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    offload_slots = torch.empty_like(slots)
    offload_state = object()
    offload_metadata = SimpleNamespace(
        kv_cache_manager=manager,
        msa_out_cache_loc=slots,
        msa_sparse_write_slots=offload_slots,
        msa_idx_k_cache=lambda _: index,
        sparse_offload_state=offload_state,
    )
    manager.offloads_layer.return_value = True
    # Each arena stores all K cells and then all V cells, three cells per plane.
    arena = torch.zeros((2, 3, *main.shape[2:]), dtype=main.dtype, device="cuda")
    scale_arena = torch.zeros((2, 3, *scales.shape[2:]), dtype=torch.uint8, device="cuda")
    arena_view = arena.permute(1, 0, 2, 3, 4)
    scale_arena_view = scale_arena.permute(1, 0, 2, 3, 4)
    expected_arena = torch.zeros_like(arena)
    expected_scale_arena = torch.zeros_like(scale_arena)

    def v_scale_bytes(token: int) -> torch.Tensor:
        """Offsets of one token's V scales in a head's 4x4-swizzled scale block."""
        return (token // 4) * 32 + torch.arange(8, device="cuda") * 4 + token % 4

    def expect_cell(cell: int, cell_token: int, page: int, page_token: int) -> None:
        """Expect the token the resident write put at (page, page_token) in an arena cell."""
        expected_arena[:, cell, :, cell_token].copy_(main[page, :, :, page_token])
        if nvfp4:
            expected_scale_arena[0, cell, :, cell_token].copy_(scales[page, 0, :, page_token])
            resident_v_scales = scales[page, 1].reshape(2, -1)[:, v_scale_bytes(page_token)]
            expected_scale_arena[1, cell].view(2, -1)[:, v_scale_bytes(cell_token)] = (
                resident_v_scales
            )

    expect_cell(2, 1, 0, 0)
    expect_cell(0, 5, 1, 1)
    expected_index = index.view(torch.uint8).clone()
    index.zero_()

    def arena_buffers(layer_idx: int, kv_layout: str, *, scales: bool = False) -> torch.Tensor:
        assert layer_idx == 3 and kv_layout == "HND"
        return scale_arena_view if scales else arena_view

    manager.get_sparse_arena_buffers.side_effect = arena_buffers
    prepared_slots = torch.tensor([257, 5, -1, -1], dtype=torch.int32, device="cuda")

    def prepare_slots(state, layer_idx, output):
        assert state is offload_state and layer_idx == 3
        output.copy_(prepared_slots)

    monkeypatch.setattr(modeling_minimaxm3, "prepare_write_slots", prepare_slots)
    resolutions = _count_plan_resolutions(monkeypatch, layer)
    offload_outputs = layer._fused_fp8_qkv_indexer_norm_rope_kv_insert(
        packed, positions, offload_metadata
    )
    assert offload_outputs is not None
    manager.prepare_sparse_write_indices.assert_called_once_with(offload_state, 3)
    # Offloading moves K/V into the arenas; Q and index-Q stay the resident outputs.
    for actual, reference in zip(offload_outputs, eager[:2]):
        torch.testing.assert_close(actual.view(torch.uint8), reference, rtol=0, atol=0)
    torch.testing.assert_close(
        arena.view(torch.uint8), expected_arena.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(scale_arena, expected_scale_arena, rtol=0, atol=0)
    torch.testing.assert_close(index.view(torch.uint8), expected_index, rtol=0, atol=0)
    assert resolutions[0] == 1

    # Resident validation must not reuse the plan that accepts the offload arena.
    if nvfp4:
        with pytest.raises(ValueError, match="MiniMax-M3 NVFP4"):
            layer._fused_producer_plan(arena_view, index, scale_arena_view, slots)
    else:
        assert layer._fused_producer_plan(arena_view, index, None, slots) is None
    assert resolutions[0] == 2

    # A plan hit still reserves and converts this step's main-KV write slots.
    arena.zero_()
    scale_arena.zero_()
    index.zero_()
    prepared_slots.copy_(torch.tensor([6, 258, -1, -1], dtype=torch.int32, device="cuda"))
    expected_arena.zero_()
    expected_scale_arena.zero_()
    expect_cell(0, 6, 0, 0)
    expect_cell(2, 2, 1, 1)
    repeated_outputs = layer._fused_fp8_qkv_indexer_norm_rope_kv_insert(
        packed, positions, offload_metadata
    )
    assert repeated_outputs is not None
    assert resolutions[0] == 2
    assert manager.prepare_sparse_write_indices.call_count == 2
    for actual, reference in zip(repeated_outputs, eager[:2]):
        torch.testing.assert_close(actual.view(torch.uint8), reference, rtol=0, atol=0)
    torch.testing.assert_close(
        arena.view(torch.uint8), expected_arena.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(scale_arena, expected_scale_arena, rtol=0, atol=0)
    torch.testing.assert_close(index.view(torch.uint8), expected_index, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 offload producer needs CUDA")
@torch.inference_mode()
def test_piecewise_offload_packed_projection_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the packed attention boundary with real norm/RoPE and index-cache writes.

    An offloaded layer whose cache the producer declines takes this fallback even
    with a cache manager present.
    """
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MiniMax-M3 MSA requires SM100 or SM103")
    layer, _, index, _ = _make_horizontal_producer_layer("nvfp4")
    packed = torch.randn((4, 11 * 128), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(4, dtype=torch.int32, device="cuda")
    manager = create_autospec(MiniMaxM3KVCacheManagerV2, instance=True, spec_set=True)
    manager.offloads_layer.return_value = True
    metadata = SimpleNamespace(
        num_tokens=2,
        kv_cache_manager=manager,
        sparse_offload_state=object(),
        msa_idx_k_cache=lambda _: index,
        msa_out_cache_loc=torch.tensor([0, 129, -1, -1], dtype=torch.int32, device="cuda"),
    )
    # The producer writes offloaded FP8 and NVFP4 arenas, so make this one decline.
    monkeypatch.setattr(
        layer, "_fused_fp8_qkv_indexer_norm_rope_kv_insert", lambda *args, **kwargs: None
    )
    main, idx = packed[:2].split([8 * 128, 3 * 128], dim=-1)
    expected = layer._sparse_projection_norm_rope(positions[:2], None, metadata, main, idx)[0]
    expected_index = index.view(torch.uint8).clone()
    index.zero_()

    def attention(q, k, v, idx_q, idx_k, meta, output):
        assert k is not None and v is not None and idx_q is not None
        output.copy_(q)

    monkeypatch.setattr(layer, "_dispatch_attention_backend", attention)
    monkeypatch.setattr(
        modeling_minimaxm3, "_extract_minimax_m3_attention_extra_attrs", lambda _: (metadata, layer)
    )

    @torch.compile(fullgraph=True)
    def run(projection, positions):
        output = projection.new_full((4, 4 * 128), -1)
        torch.ops.trtllm.minimax_m3_attn_custom_op_inplace(
            None, None, None, None, None, projection, positions, "3", output
        )
        return output

    actual = run(packed, positions)
    torch.testing.assert_close(actual[:2], expected.to(actual.dtype), rtol=0, atol=0)
    assert (actual[2:] == -1).all()
    torch.testing.assert_close(index.view(torch.uint8), expected_index, rtol=0, atol=0)


class _PassThroughProjection(nn.Module):
    """o_proj stand-in that returns the attention output unchanged."""

    def forward(self, x: torch.Tensor, all_reduce_params: object = None) -> torch.Tensor:
        return x


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 producer layer needs CUDA")
@torch.inference_mode()
def test_compiled_offload_keeps_the_captured_producer_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """While compiling, an offloaded layer routes its packed projection to the eager boundary.

    The captured producer writes the paged cache views staged before compilation. An
    offloaded layer writes its new tokens into sparse cache arena cells reserved each step.
    """
    layer, _, _, _ = _make_horizontal_producer_layer("fp8")
    layer.register_to_config = True
    layer.o_proj = _PassThroughProjection()
    hidden = torch.randn((2, 11 * 128), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(2, dtype=torch.int32, device="cuda")
    # No staged cache views: the captured producer would read them.
    metadata = SimpleNamespace(sparse_offload_state=object())
    boundary_calls = []

    def captured_producer(*args: object) -> None:
        raise AssertionError("the captured producer must not write an offloaded layer")

    def attention_boundary(*args: object) -> None:
        boundary_calls.append(args)
        args[-1].zero_()

    monkeypatch.setattr(modeling_minimaxm3, "is_torch_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.trtllm, "minimax_m3_fused_sparse_qkv_producer", captured_producer)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "minimax_m3_qkv_index_proj",
        lambda hidden_states, position_ids, layer_idx: layer.qkv_proj(hidden_states),
    )
    monkeypatch.setattr(
        modeling_minimaxm3, "maybe_bcg_minimax_m3_attn_custom_op_inplace", attention_boundary
    )
    output = layer._sparse_forward(positions, hidden, metadata)
    assert len(boundary_calls) == 1
    packed, position_ids, layer_idx = boundary_calls[0][5:8]
    assert packed is not None and position_ids is positions and layer_idx == layer.layer_idx_str
    torch.testing.assert_close(packed, hidden, rtol=0, atol=0)
    assert output.shape == (2, layer.num_heads * layer.head_dim)


class _ReachedProducerLaunch(Exception):
    """Raised once the producer passed every check and starts building kernel arguments."""


class _PositionsAtLaunch:
    """position_ids stand-in that stops the producer right before its kernel launch."""

    def reshape(self, *shape: int) -> torch.Tensor:
        """The producer reshapes positions only after its plan and capacity checks pass."""
        raise _ReachedProducerLaunch


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
@torch.inference_mode()
def test_horizontal_producer_plan_reuses_and_invalidates(
    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
) -> None:
    """The producer plan is validated once per distinct set of cache views and parameters."""
    layer, main, index, scales = _make_horizontal_producer_layer(kv_dtype)
    nvfp4 = kv_dtype == "nvfp4"
    views = {
        "buffers": main,
        "index_k_cache": index,
        "scale_buffers": scales if nvfp4 else None,
        "out_cache_loc": torch.zeros(4, dtype=torch.int32, device="cuda"),
    }
    calls = _count_plan_resolutions(monkeypatch, layer)

    plan = layer._fused_producer_plan(**views)
    assert plan is not None
    assert layer._fused_producer_plan(**views) is plan
    assert calls[0] == 1

    def expect_miss(supported: bool = True, **new_views: torch.Tensor) -> object:
        """Assert the next lookup re-validates once and the one after it hits."""
        before = calls[0]
        views.update(new_views)
        new_plan = layer._fused_producer_plan(**views)
        assert calls[0] == before + 1
        assert (new_plan is not None) == supported
        assert layer._fused_producer_plan(**views) is new_plan
        assert calls[0] == before + 1
        return new_plan

    expect_miss(buffers=main.clone())
    expect_miss(index_k_cache=index.clone())
    expect_miss(out_cache_loc=views["out_cache_loc"].clone())
    if nvfp4:
        expect_miss(scale_buffers=scales.clone())
    norms = (layer.q_norm, layer.k_norm, layer.index_q_norm, layer.index_k_norm)
    for position, norm in enumerate(norms):
        norm.weight = nn.Parameter(norm.weight.detach().clone())
        assert expect_miss()[1][6 + position] is norm.weight
    # Mismatched epsilons reject the plan; once they agree again it resolves with the new value.
    layer.k_norm.variance_epsilon = 1e-5
    expect_miss(supported=False)
    for norm in norms:
        norm.variance_epsilon = 1e-5
    assert expect_miss()[1][5] == 1e-5
    layer.rotary_emb.rotary_cos_sin = layer.rotary_emb.rotary_cos_sin.clone()
    assert expect_miss()[1][10] is layer.rotary_emb.rotary_cos_sin

    layer.qkv_proj.inv_kv_scales = layer.qkv_proj.inv_kv_scales.clone()
    if nvfp4:
        assert expect_miss()[0] is layer.qkv_proj.inv_kv_scales
    else:
        # FP8 layers do not read the NVFP4 KV scales, so replacing them keeps the plan.
        before = calls[0]
        assert layer._fused_producer_plan(**views) is not None
        assert calls[0] == before


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
@pytest.mark.parametrize(
    "kv_dtype, layout",
    [
        ("fp8", "int64_slots"),
        ("nvfp4", "int64_slots"),
        ("fp8", "strided_slots"),
        ("nvfp4", "padded_head_rows"),
    ],
)
@torch.inference_mode()
def test_horizontal_producer_plan_caches_unsupported_layout(
    monkeypatch: pytest.MonkeyPatch, kv_dtype: str, layout: str
) -> None:
    """An unsupported layout resolves to ``None`` once and stays ``None`` without re-validating."""
    layer, main, index, scales = _make_horizontal_producer_layer(kv_dtype)
    # The supported slot table is the head of a larger allocation, so the strided view below shares
    # its address and shape and differs only in stride.
    backing = torch.zeros(8, dtype=torch.int32, device="cuda")
    slots = backing[:4]
    supported = (main, index, scales if kv_dtype == "nvfp4" else None, slots)
    if layout == "int64_slots":
        unsupported = (*supported[:3], slots.to(torch.int64))
    elif layout == "strided_slots":
        strided = backing[::2]
        assert (strided.data_ptr(), strided.shape) == (slots.data_ptr(), slots.shape)
        unsupported = (*supported[:3], strided)
    else:
        # Rows padded past 128 per head: valid HND geometry the packed producer cannot write.
        padded = torch.zeros((2, 2, 2, 129, 64), dtype=torch.uint8, device="cuda")[:, :, :, :128]
        unsupported = (padded, *supported[1:])
    calls = _count_plan_resolutions(monkeypatch, layer)

    # The same layer accepts its supported views, so the rejection below is the layout's alone.
    plan = layer._fused_producer_plan(*supported)
    assert plan is not None
    assert calls[0] == 1
    assert layer._fused_producer_plan(*unsupported) is None
    assert layer._fused_producer_plan(*unsupported) is None
    assert calls[0] == 2
    assert layer._fused_producer_plan(*supported) is plan
    assert calls[0] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
@torch.inference_mode()
def test_horizontal_producer_checks_slot_capacity_after_plan_hit(
    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
) -> None:
    """A cached plan does not skip the per-step check that every packed row has a slot."""
    layer, main, index, scales = _make_horizontal_producer_layer(kv_dtype)
    slots = torch.zeros(2, dtype=torch.int32, device="cuda")
    cache_tensors = (main, index, scales if kv_dtype == "nvfp4" else None, slots)
    metadata = SimpleNamespace(kv_cache_manager=None)
    calls = _count_plan_resolutions(monkeypatch, layer)

    def produce(num_rows: int) -> object:
        """Run the producer over ``num_rows`` packed rows against the two-slot table."""
        packed = torch.zeros((num_rows, 11 * 128), dtype=torch.bfloat16, device="cuda")
        return layer._fused_fp8_qkv_indexer_norm_rope_kv_insert(
            packed, _PositionsAtLaunch(), metadata, cache_tensors=cache_tensors
        )

    with pytest.raises(_ReachedProducerLaunch):
        produce(2)
    assert calls[0] == 1
    assert produce(3) is None
    assert calls[0] == 1
    with pytest.raises(_ReachedProducerLaunch):
        produce(1)
    assert calls[0] == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
@torch.inference_mode()
def test_horizontal_producer_plan_cache_is_bounded() -> None:
    """Distinct cache views never grow the per-layer plan cache past its bound."""
    layer, main, index, _ = _make_horizontal_producer_layer("fp8")
    bound = modeling_minimaxm3._MAX_FUSED_PRODUCER_PLANS
    slot_tables = [torch.zeros(4, dtype=torch.int32, device="cuda") for _ in range(2 * bound + 4)]
    plan = None
    for slots in slot_tables:
        plan = layer._fused_producer_plan(main, index, None, slots)
        assert plan is not None
        assert len(layer.__dict__["_fused_producer_plans"]) <= bound
    assert layer._fused_producer_plan(main, index, None, slot_tables[-1]) is plan


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 fused QK-norm+RoPE needs CUDA")
def test_minimax_m3_fused_qk_norm_rope_main_matches_separate():
    """Fused main-branch helper matches separate norm plus partial RoPE.

    Covers the helper's wiring against the path it replaces: partial rotary dim,
    theta and neox flag from RopeParams, Gemma scaling, per-head norm weights,
    and the norm epsilon.
    """
    _, model_cfg = _make_fused_qk_norm_rope_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
    )
    device = torch.device("cuda")
    dtype = torch.bfloat16
    head_dim = attn.head_dim

    torch.manual_seed(0)
    attn.q_norm.weight = torch.nn.Parameter(torch.randn(head_dim, dtype=dtype, device=device) * 0.2)
    attn.k_norm.weight = torch.nn.Parameter(torch.randn(head_dim, dtype=dtype, device=device) * 0.2)

    seq = 6
    qkv = torch.randn(seq, attn.q_size + 2 * attn.kv_size, dtype=dtype, device=device)
    position_ids = torch.arange(seq, dtype=torch.int32, device=device) + 3

    # Fused path.
    fused = attn._fused_qk_norm_rope(
        qkv.clone(),
        position_ids,
        num_heads_q=attn.num_heads,
        num_heads_k=attn.num_key_value_heads,
        num_heads_v=attn.num_key_value_heads,
        head_dim=head_dim,
        q_norm=attn.q_norm,
        k_norm=attn.k_norm,
    )
    assert fused is not None, "bf16 qkv + position_ids must take the fused path"
    q_f, k_f, v_f = fused.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

    # Separate fallback path.
    q_s, k_s, v_s = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q_s, k_s = attn.apply_qk_norm(q_s, k_s)
    q_s, k_s = attn.rotary_emb(position_ids, [q_s, k_s])

    torch.testing.assert_close(q_f.contiguous(), q_s.contiguous(), rtol=5e-2, atol=1e-1)
    torch.testing.assert_close(k_f.contiguous(), k_s.contiguous(), rtol=5e-2, atol=1e-1)
    # V is untouched by both paths.
    torch.testing.assert_close(v_f.contiguous(), v_s.contiguous(), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 fused QK-norm+RoPE needs CUDA")
def test_minimax_m3_fused_qk_norm_rope_index_matches_separate():
    """Fused index-branch helper matches the separate path.

    The index branch norms and rotates the concatenated idx_q (per-head) and
    idx_k (single replicated head) with num_heads_v=0, then splits back.
    """
    _, model_cfg = _make_fused_qk_norm_rope_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )
    device = torch.device("cuda")
    dtype = torch.bfloat16
    sparse_index_dim = attn.sparse_index_dim
    num_index_heads = attn.sparse_num_index_heads

    torch.manual_seed(1)
    attn.index_q_norm.weight = torch.nn.Parameter(
        torch.randn(sparse_index_dim, dtype=dtype, device=device) * 0.3
    )
    attn.index_k_norm.weight = torch.nn.Parameter(
        torch.randn(sparse_index_dim, dtype=dtype, device=device) * 0.3
    )

    seq = 5
    idx_q = torch.randn(seq, num_index_heads * sparse_index_dim, dtype=dtype, device=device)
    idx_k = torch.randn(seq, sparse_index_dim, dtype=dtype, device=device)
    position_ids = torch.arange(seq, dtype=torch.int32, device=device) + 7

    # Fused path over concatenated [idx_q, idx_k].
    fused = attn._fused_qk_norm_rope(
        torch.cat([idx_q, idx_k], dim=-1),
        position_ids,
        num_heads_q=num_index_heads,
        num_heads_k=1,
        num_heads_v=0,
        head_dim=sparse_index_dim,
        q_norm=attn.index_q_norm,
        k_norm=attn.index_k_norm,
    )
    assert fused is not None
    iq_f, ik_f = fused.split([num_index_heads * sparse_index_dim, sparse_index_dim], dim=-1)

    # Separate fallback path.
    iq_s, ik_s = attn.apply_index_qk_norm(idx_q, idx_k)
    iq_s, ik_s = attn.rotary_emb(position_ids, [iq_s, ik_s])

    torch.testing.assert_close(iq_f.contiguous(), iq_s.contiguous(), rtol=5e-2, atol=1e-1)
    torch.testing.assert_close(ik_f.contiguous(), ik_s.contiguous(), rtol=5e-2, atol=1e-1)


@pytest.mark.cpu_only
def test_minimax_m3_fp8_indexer_rejects_different_qk_norm_epsilons() -> None:
    """The fused kernel has one epsilon, so Q/K norms must agree."""
    attn = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
    nn.Module.__init__(attn)
    backend = MiniMaxM3MsaSparseAttention.__new__(MiniMaxM3MsaSparseAttention)
    backend.indexer_kv_dtype = "fp8"
    attn.attn = backend
    attn.rotary_emb = object()
    attn.pos_embd_params = SimpleNamespace(
        rope=SimpleNamespace(dim=64, theta=5000000.0),
        is_neox=True,
    )
    attn.use_gemma_norm = True
    attn.index_q_norm = SimpleNamespace(variance_epsilon=1e-6)
    attn.index_k_norm = SimpleNamespace(variance_epsilon=1e-5)

    with pytest.raises(ValueError, match=r"identical index Q/K RMSNorm epsilon"):
        attn._fused_fp8_index_qk_norm_rope(
            torch.empty(1, 640, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int32),
            (SimpleNamespace()),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 fused QK-norm+RoPE needs CUDA")
def test_minimax_m3_fused_qk_norm_rope_fallbacks():
    """The fused helper returns None (fallback) for non-bf16 or no position_ids."""
    _, model_cfg = _make_fused_qk_norm_rope_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=0,
        is_sparse_attention_layer=False,
    )
    device = torch.device("cuda")
    seq = 3
    total = attn.q_size + 2 * attn.kv_size
    position_ids = torch.arange(seq, dtype=torch.int32, device=device)

    # No position_ids means RoPE cannot run, so fall back.
    qkv_bf16 = torch.randn(seq, total, dtype=torch.bfloat16, device=device)
    assert (
        attn._fused_qk_norm_rope(
            qkv_bf16,
            None,
            num_heads_q=attn.num_heads,
            num_heads_k=attn.num_key_value_heads,
            num_heads_v=attn.num_key_value_heads,
            head_dim=attn.head_dim,
            q_norm=attn.q_norm,
            k_norm=attn.k_norm,
        )
        is None
    )

    # Non-bf16 activations hit the bf16-only guard, so fall back.
    qkv_fp16 = torch.randn(seq, total, dtype=torch.float16, device=device)
    assert (
        attn._fused_qk_norm_rope(
            qkv_fp16,
            position_ids,
            num_heads_q=attn.num_heads,
            num_heads_k=attn.num_key_value_heads,
            num_heads_v=attn.num_key_value_heads,
            head_dim=attn.head_dim,
            q_norm=attn.q_norm,
            k_norm=attn.k_norm,
        )
        is None
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_expect_fused_qk_norm_rope_predicate():
    """bf16 activations plus position_ids require the fused kernel.

    M3 keeps bf16 attention activations under every quantization flavor, so a
    runtime fallback there trips the forward assertions. Non-bf16 activations or
    missing position_ids relax the expectation.
    """
    _, model_cfg = _make_fused_qk_norm_rope_test_config()
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )
    device = torch.device("cuda")
    position_ids = torch.arange(4, dtype=torch.int32, device=device)

    # bf16 activations require fusion.
    assert attn.attn_activation_dtype == torch.bfloat16
    assert attn._expect_fused_qk_norm_rope(position_ids) is True

    # No position_ids means RoPE cannot run, so a fallback is allowed.
    assert attn._expect_fused_qk_norm_rope(None) is False

    # Non-bf16 activations allow a fallback with no assertion.
    attn.attn_activation_dtype = torch.float16
    assert attn._expect_fused_qk_norm_rope(position_ids) is False


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 attention construction needs CUDA")
def test_minimax_m3_attention_real_config_index_branch_shapes():
    """Real M3 config → sparse-layer index branch has the checkpoint's shapes.

    Asserts the fused index projection in numbers:
      * index_qk_proj.out_features == 640 (4 * 128 + 128), replicated. Source
        weights (512, 6144) + (128, 6144) merge into (640, 6144) at load time.
      * index_q_norm / index_k_norm weights have shape (128,).
    """
    pytest.importorskip("transformers")
    cfg = AutoConfig.from_pretrained(_checkpoint_path(), trust_remote_code=True)
    text_cfg = get_text_config(cfg)
    # ``MiniMaxM3Model.__init__`` normalises ``torch_dtype`` to a real
    # ``torch.dtype`` before constructing layers (the HF config stores it
    # as the string ``"bfloat16"``). Mirror that here so the standalone
    # attention construction does not blow up inside the RMSNorm
    # ``torch.zeros(..., dtype=dtype)`` call.
    if isinstance(getattr(text_cfg, "torch_dtype", None), str):
        text_cfg.torch_dtype = torch.bfloat16
    elif getattr(text_cfg, "torch_dtype", None) is None:
        text_cfg.torch_dtype = torch.bfloat16

    model_cfg = ModelConfig(
        pretrained_config=text_cfg,
        mapping=Mapping(),
        skip_create_weights_in_init=True,
    )
    attn = MiniMaxM3Attention(
        model_config=model_cfg,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )

    sparse_cfg = text_cfg.sparse_attention_config
    num_index_heads = int(sparse_cfg["sparse_num_index_heads"])
    sparse_index_dim = int(sparse_cfg["sparse_index_dim"])
    assert num_index_heads == 4
    assert sparse_index_dim == 128

    assert attn.index_q_size == num_index_heads * sparse_index_dim
    assert attn.index_k_size == sparse_index_dim
    assert attn.index_qk_proj.in_features == int(text_cfg.hidden_size)
    assert attn.index_qk_proj.out_features == num_index_heads * sparse_index_dim + sparse_index_dim
    assert attn.index_qk_proj.tp_mode == modeling_minimaxm3.TensorParallelMode.COLUMN
    assert not hasattr(attn, "index_q_proj")
    assert not hasattr(attn, "index_k_proj")

    # Per-head Gemma index norms: width sparse_index_dim.
    assert tuple(attn.index_q_norm.weight.shape) == (sparse_index_dim,)
    assert tuple(attn.index_k_norm.weight.shape) == (sparse_index_dim,)
    assert attn.index_q_norm.use_gemma is True
    assert attn.index_k_norm.use_gemma is True

    # Main Q/K norm shapes follow head_dim, not hidden_size.
    head_dim = int(text_cfg.head_dim)
    assert tuple(attn.q_norm.weight.shape) == (head_dim,)
    assert tuple(attn.k_norm.weight.shape) == (head_dim,)

    # Partial RoPE rotates rotary_dim of head_dim.
    assert attn.pos_embd_params.rope.dim == int(text_cfg.rotary_dim)
    assert attn.pos_embd_params.rope.dim < head_dim


# ---------------------------------------------------------------------------
# Routing-method unit tests (CPU)
# ---------------------------------------------------------------------------


def test_minimax_m3_routing_method_applies_routed_scaling_factor():
    """MiniMaxM3MoeRoutingMethod multiplies renormalized weights by scaling."""
    num_experts = 8
    top_k = 2
    bias = torch.zeros(num_experts, dtype=torch.float32)

    def bias_fn():
        return bias

    torch.manual_seed(0)
    logits = torch.randn(4, num_experts, dtype=torch.float32) * 3.0

    base = MiniMaxM2MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=bias_fn,
    )
    scaled = MiniMaxM3MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=bias_fn,
        routed_scaling_factor=2.0,
    )

    base_idx, base_weights = base.apply(logits)
    scaled_idx, scaled_weights = scaled.apply(logits)

    torch.testing.assert_close(base_idx, scaled_idx)
    torch.testing.assert_close(scaled_weights, base_weights * 2.0, rtol=0, atol=0)


def test_minimax_m3_routing_method_default_scale_is_identity():
    num_experts = 8
    top_k = 2
    bias = torch.zeros(num_experts, dtype=torch.float32)

    torch.manual_seed(0)
    logits = torch.randn(4, num_experts, dtype=torch.float32) * 3.0

    base = MiniMaxM2MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=lambda: bias,
    )
    same = MiniMaxM3MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=lambda: bias,
        routed_scaling_factor=1.0,
    )
    _, base_weights = base.apply(logits)
    _, same_weights = same.apply(logits)
    torch.testing.assert_close(same_weights, base_weights, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="fused MiniMax-M3 routing requires CUDA")
@pytest.mark.parametrize("num_tokens", [1, 64, 8192])
def test_minimax_m3_fused_routing_matches_reference(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    num_experts = 128
    top_k = 4
    routed_scaling_factor = 2.0
    logits = torch.full((num_tokens, num_experts), -4.0, device="cuda", dtype=torch.float32)
    token_offsets = torch.arange(num_tokens, device="cuda", dtype=torch.int64).unsqueeze(1)
    expert_offsets = torch.arange(top_k, device="cuda", dtype=torch.int64).unsqueeze(0)
    selected_experts = (token_offsets + expert_offsets) % num_experts
    selected_logits = torch.tensor([4.0, 3.0, 2.0, 1.0], device="cuda").expand(num_tokens, -1)
    logits.scatter_(1, selected_experts, selected_logits)
    bias = torch.linspace(-0.01, 0.01, num_experts, device="cuda", dtype=torch.float32)

    fused = MiniMaxM3MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=lambda: bias,
        routed_scaling_factor=routed_scaling_factor,
    )

    scores = torch.sigmoid(logits)
    _, reference_idx = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False)
    reference_weights = scores.gather(1, reference_idx)
    reference_idx = reference_idx.to(torch.int32)
    reference_weights = (
        reference_weights / (reference_weights.sum(dim=-1, keepdim=True) + 1e-20)
    ) * routed_scaling_factor

    monkeypatch.setattr(
        MiniMaxM2MoeRoutingMethod,
        "apply",
        (
            lambda *_args, **_kwargs: pytest.fail(
                "production FP32 routing used the PyTorch fallback"
            )
        ),
    )
    fused_idx, fused_weights = fused.apply(logits)

    reference_order = reference_idx.argsort(dim=-1)
    fused_order = fused_idx.argsort(dim=-1)
    reference_idx = reference_idx.gather(1, reference_order)
    reference_weights = reference_weights.gather(1, reference_order)
    fused_idx = fused_idx.gather(1, fused_order)
    fused_weights = fused_weights.gather(1, fused_order)

    torch.testing.assert_close(fused_idx, reference_idx, rtol=0, atol=0)
    torch.testing.assert_close(fused_weights, reference_weights, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="fused MiniMax-M3 routing requires CUDA")
def test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs() -> None:
    num_tokens = 64
    num_experts = 128
    torch.manual_seed(1)
    logits = torch.empty(num_tokens, num_experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.1
    routing = MiniMaxM3MoeRoutingMethod(
        top_k=4,
        num_experts=num_experts,
        callable_e_score_correction_bias=lambda: bias,
        routed_scaling_factor=2.0,
    )

    logits.normal_()
    routing.apply(logits)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_idx, graph_weights = routing.apply(logits)

    logits.normal_(mean=1.0, std=2.0)
    reference_idx, reference_weights = routing.apply(logits.clone())
    graph.replay()

    torch.testing.assert_close(graph_idx, reference_idx, rtol=0, atol=0)
    torch.testing.assert_close(graph_weights, reference_weights, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_minimax_m3_gate_dummy_state_splits_the_weight_as_a_load_does() -> None:
    """Dummy weights give the router the BF16 split weight a checkpoint load gives it."""
    loaded, dummy = (
        modeling_minimaxm3.MiniMaxM3Gate(64, 8, top_k=2, routed_scaling_factor=1.0)
        for _ in range(2)
    )
    weight = torch.randn(8, 64) * 0.02
    loaded.load_weights([{"weight": weight}])
    dummy.weight.data.copy_(weight)
    dummy.initialize_dummy_state(low=-1e-3, high=1e-3, seed=0)
    assert torch.equal(dummy.split_weight, loaded.split_weight)


@pytest.mark.cpu_only
def test_minimax_m3_gate_dummy_state_skips_a_stripped_gate() -> None:
    """Dummy weights leave alone a gate whose layer another pipeline rank runs: its
    weights are removed, so it has no weight to split."""
    gate = modeling_minimaxm3.MiniMaxM3Gate(64, 8, top_k=2, routed_scaling_factor=1.0)
    remove_weights(gate)
    initialize_dummy_weights(gate)
    assert not hasattr(gate, "split_weight")


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 router gate needs CUDA")
@pytest.mark.parametrize("num_tokens", [1, 64, 2048])
def test_minimax_m3_gate_stays_fp32_when_tf32_is_allowed(num_tokens: int) -> None:
    """The router GEMM is FP32 (as in SGLang) even when torch runs fp32 matmuls as TF32."""
    hidden_size, num_experts = 6144, 128
    torch.manual_seed(0)
    gate = modeling_minimaxm3.MiniMaxM3Gate(
        hidden_size, num_experts, top_k=4, routed_scaling_factor=2.0
    ).cuda()
    gate.weight.data.normal_(std=0.02)
    hidden = torch.randn(num_tokens, hidden_size, device="cuda").bfloat16()
    replay_hidden = torch.randn(num_tokens, hidden_size, device="cuda").bfloat16()
    reference = hidden.double() @ gate.weight.double().t()
    scale = reference.abs().max()

    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        logits = gate(hidden)
        tf32_logits = torch.nn.functional.linear(hidden.float(), gate.weight)
        static_hidden = hidden.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            gate(static_hidden)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_logits = gate(static_hidden)
        static_hidden.copy_(replay_hidden)
        graph.replay()
        replay_reference = gate(replay_hidden)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous

    assert logits.dtype == torch.float32 and logits.shape == (num_tokens, num_experts)
    assert float((logits.double() - reference).abs().max() / scale) < 1e-5
    if num_tokens == 2048:
        # The bound above only means something if F.linear really runs as TF32 here.
        assert float((tf32_logits.double() - reference).abs().max() / scale) > 1e-4
    torch.testing.assert_close(graph_logits, replay_reference, rtol=0, atol=0)


def _router_topk_mismatches(
    logits: torch.Tensor, reference: torch.Tensor, bias: torch.Tensor, top_k: int, tie: float
) -> int:
    """Rows whose sigmoid + bias top-k expert set differs from the FP64 reference.

    Rows whose reference k-th and (k+1)-th scores are within ``tie`` are not counted.
    """
    scores = torch.sigmoid(logits.double()) + bias.double()
    ref_scores = torch.sigmoid(reference.double()) + bias.double()
    got = torch.sort(torch.topk(scores, top_k, dim=-1).indices, dim=-1).values
    ref_values, ref_indices = torch.topk(ref_scores, top_k + 1, dim=-1)
    want = torch.sort(ref_indices[:, :top_k], dim=-1).values
    clear = (ref_values[:, top_k - 1] - ref_values[:, top_k]) > tie
    return int(((got != want).any(dim=-1) & clear).sum())


@pytest.mark.cpu_only
def test_minimax_m3_split_router_weight_reconstructs_fp32() -> None:
    """The three BF16 terms of the router weight sum back to the FP32 weight exactly."""
    torch.manual_seed(0)
    weight = torch.randn(128, 6144) * 0.02
    split = modeling_minimaxm3.split_router_weight_bf16(weight)
    assert split.dtype == torch.bfloat16 and split.shape == (128, 3 * 6144)
    total = sum(term.double() for term in split.split(6144, dim=1))
    torch.testing.assert_close(total, weight.double(), rtol=0, atol=0)
    with pytest.raises(ValueError):
        modeling_minimaxm3.split_router_weight_bf16(weight.bfloat16())


@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 router gate needs CUDA")
@pytest.mark.parametrize("rows", [33, 96, 256])
def test_minimax_m3_gate_bf16_split_matches_fp32_router(rows: int) -> None:
    """The BF16-split GEMM matches the FP32 router in logits and top-k.

    Inputs are BF16 norm outputs, as on the serving path. Logits are compared with an
    FP64 reference and with the FP32 cuBLAS router; the top-4 sets of sigmoid + bias must
    match the FP64 reference on every row that is not a near-tie.
    """
    hidden_size, num_experts, top_k = 6144, 128, 4
    torch.manual_seed(rows)
    gate = modeling_minimaxm3.MiniMaxM3Gate(
        hidden_size, num_experts, top_k=top_k, routed_scaling_factor=1.0
    ).cuda()
    weight = torch.randn(num_experts, hidden_size, device="cuda") * 0.02
    bias = torch.randn(num_experts, device="cuda") * 0.05
    gate.load_weights([{"weight": weight, "e_score_correction_bias": bias}])
    assert gate.split_weight is not None

    mismatches, fp32_mismatches, total = 0, 0, 0
    for _ in range(8):
        y = torch.randn(rows, hidden_size, device="cuda").bfloat16()
        logits = gate(y)
        assert logits.dtype == torch.float32 and logits.shape == (rows, num_experts)
        reference = y.double() @ weight.double().t()
        fp32_logits = torch.ops.trtllm.cublas_mm(
            y.float(), weight.t(), bias=None, out_dtype=torch.float32
        )
        scale = float(reference.abs().max())
        assert float((logits.double() - reference).abs().max()) / scale < 1e-5
        assert float((fp32_logits.double() - reference).abs().max()) / scale < 1e-5
        mismatches += _router_topk_mismatches(
            logits, reference, gate.e_score_correction_bias, top_k, 1e-5
        )
        fp32_mismatches += _router_topk_mismatches(
            fp32_logits, reference, gate.e_score_correction_bias, top_k, 1e-5
        )
        total += rows
    assert mismatches == 0, (
        f"{mismatches}/{total} top-{top_k} flips (FP32 router: {fp32_mismatches})"
    )

    # CUDA graph capture and replay of the split path at this row count.
    static_y = torch.randn(rows, hidden_size, device="cuda").bfloat16()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        gate(static_y.clone())
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_logits = gate(static_y)
    new_y = torch.randn(rows, hidden_size, device="cuda").bfloat16()
    static_y.copy_(new_y)
    graph.replay()
    torch.testing.assert_close(graph_logits, gate(new_y), rtol=0, atol=0)

    # Reloading the router weight refreshes the split buffer in place, so the
    # captured graph computes with the new weight.
    before_refit = graph_logits.clone()
    new_weight = torch.randn(num_experts, hidden_size, device="cuda") * 0.02
    gate.load_weights([{"weight": new_weight, "e_score_correction_bias": bias}])
    graph.replay()
    assert not torch.equal(graph_logits, before_refit)
    torch.testing.assert_close(graph_logits, gate(new_y), rtol=0, atol=0)
    reference = new_y.double() @ new_weight.double().t()
    assert (
        float((graph_logits.double() - reference).abs().max()) / float(reference.abs().max()) < 1e-5
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 needs CUDA")
def test_text_norm_weights_real_loader_smoke(monkeypatch: pytest.MonkeyPatch):
    """real ``_load_weights_impl_v2`` populates norm parameters.

    Constructs a memory-safe stub containing the top-level ``model.norm``
    and the first decoder layer's ``input_layernorm`` and
    ``post_attention_layernorm`` (each a 6144-dim BF16
    :class:`RMSNorm`, ~12 KB on CUDA), reads the corresponding tensors
    from the real checkpoint via ``safetensors``, strips the
    ``language_model.`` prefix exactly as the M3 VL wrapper does, and
    invokes :func:`_load_weights_impl_v2` end-to-end. The test fails if any
    target parameter remains at its zero-initialisation, proving the
    canonical loader walks the module tree and copies the correct source
    keys for these BF16 parameters.

    Why this slice: ``input_layernorm`` / ``post_attention_layernorm`` /
    ``model.norm`` exercise the loader's ``filter_weights`` + per-module
    copy path on real tensor handles.
    """
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")

    checkpoint = _checkpoint_path()
    cfg = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    text_cfg = get_text_config(cfg)

    eps = float(text_cfg.rms_norm_eps)
    use_gemma = bool(getattr(text_cfg, "use_gemma_norm", False))
    hidden = int(text_cfg.hidden_size)
    dtype = torch.bfloat16
    device = torch.device("cuda")

    # Memory-safe stub matching the M3 module tree for the three norms.
    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = RMSNorm(
                hidden_size=hidden,
                eps=eps,
                dtype=dtype,
                device=device,
                use_gemma=use_gemma,
            )
            self.post_attention_layernorm = RMSNorm(
                hidden_size=hidden,
                eps=eps,
                dtype=dtype,
                device=device,
                use_gemma=use_gemma,
            )

    class _ModelInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = RMSNorm(
                hidden_size=hidden,
                eps=eps,
                dtype=dtype,
                device=device,
                use_gemma=use_gemma,
            )
            self.layers = nn.ModuleList([_Layer()])

    class _LoaderStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model_config = ModelConfig(pretrained_config=text_cfg, mapping=Mapping())
            self.config = text_cfg
            self.model = _ModelInner()

    stub = _LoaderStub()

    # Sanity: the RMSNorm init zero-fills the gemma path; if any tensor is
    # already equal to its checkpoint value we would not be testing the copy.
    assert torch.all(stub.model.norm.weight == 0)
    assert torch.all(stub.model.layers[0].input_layernorm.weight == 0)
    assert torch.all(stub.model.layers[0].post_attention_layernorm.weight == 0)

    targets = [
        "language_model.model.norm.weight",
        "language_model.model.layers.0.input_layernorm.weight",
        "language_model.model.layers.0.post_attention_layernorm.weight",
    ]

    # Group source keys by safetensors shard for efficient reads.
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    by_shard: dict = {}
    for key in targets:
        shard = weight_map[key]
        by_shard.setdefault(shard, []).append(key)

    raw_weights: dict = {}
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(checkpoint, shard), framework="pt", device="cpu") as sf:
            for k in keys:
                raw_weights[k] = sf.get_tensor(k)

    # Strip `language_model.` exactly as `MiniMaxM3VLForConditionalGeneration`
    # does at load time. Confirm the stripped keyspace matches the inner
    # loader's expectation.
    text_weights, ignored = _strip_language_model_prefix(raw_weights)
    assert ignored == {}, f"unexpectedly stripped {len(ignored)} entries: {ignored!r}"
    assert set(text_weights.keys()) == {
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    }

    # Invoke the canonical loader. `_load_weights_impl_v2` walks the stub's
    # module tree and uses the generic per-parameter copy fallback because
    # RMSNorm does not define ``load_weights``. Disable the parallel
    # executor so a failure surfaces immediately rather than as a thread
    # traceback (the parallel path is exercised in production; for this
    # tiny 3-module slice the serial walk is what the test should observe).
    monkeypatch.setenv("TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL", "True")
    weight_mapper = MiniMaxM3HfWeightMapper()
    weight_mapper.init_model_and_config(stub, stub.model_config)
    _load_weights_impl_v2(
        stub,
        text_weights,
        weight_mapper,
        allow_partial_loading=True,
    )

    # The three norms should now hold the source tensors' values.
    torch.testing.assert_close(
        stub.model.norm.weight.detach().cpu().to(torch.bfloat16),
        raw_weights["language_model.model.norm.weight"].to(torch.bfloat16),
    )
    torch.testing.assert_close(
        stub.model.layers[0].input_layernorm.weight.detach().cpu().to(torch.bfloat16),
        raw_weights["language_model.model.layers.0.input_layernorm.weight"].to(torch.bfloat16),
    )
    torch.testing.assert_close(
        stub.model.layers[0].post_attention_layernorm.weight.detach().cpu().to(torch.bfloat16),
        raw_weights["language_model.model.layers.0.post_attention_layernorm.weight"].to(
            torch.bfloat16
        ),
    )

    # Independent sanity: at least one tensor must be non-zero, i.e. the
    # loader actually performed the copy.
    assert torch.any(stub.model.norm.weight != 0)


# ---------------------------------------------------------------------------
# Attention DP construction for the dense MLP / MoE shared expert
# ---------------------------------------------------------------------------
#
# Under ``enable_attention_dp=True`` each rank processes a rank-local
# set of tokens. The base ``Attention`` re-maps tp_size=1 internally so
# qkv_proj/o_proj are replicated. The MiniMax-M3 dense MLP / MoE shared
# expert (a ``GatedMLP`` built by ``_build_swiglu_oai_dense_mlp``) must
# follow the same pattern: ``overridden_tp_size=1`` + ``reduce_output=
# False`` so it runs replicated under ADP. A ROW-parallel all-reduce
# across ADP ranks would mix outputs from independent rank-local token
# sets and produce wrong results. This test pins the construction-level
# invariants of that contract.


@pytest.mark.gpu
@pytest.mark.skipif(
    not _has_cuda(), reason="MiniMax-M3 MLP construction needs CUDA backend selection"
)
def test_minimax_m3_swiglu_oai_dense_mlp_under_adp_is_replicated():
    """``_build_swiglu_oai_dense_mlp`` under ``enable_attention_dp=True``
    must produce a ``GatedMLP`` whose Linear layers are replicated
    (full-width in_features/out_features) with ``reduce_output=False``
    on ``down_proj``. Without this the dense MLP / shared expert would
    all-reduce across ADP ranks and mix outputs from independent
    rank-local token sets.
    """
    text_cfg = _wrap_dict_as_config(
        {
            "hidden_size": 128,
            "intermediate_size": 64,
            "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0,
            "torch_dtype": torch.bfloat16,
        }
    )
    # Simulate ADP with tp_size=4; world_size matches so Mapping
    # validation passes.
    model_cfg = ModelConfig(
        pretrained_config=text_cfg,
        mapping=Mapping(world_size=4, tp_size=4, pp_size=1, rank=0, enable_attention_dp=True),
        skip_create_weights_in_init=True,
    )

    intermediate = 64
    hidden = int(text_cfg.hidden_size)
    mlp = _build_swiglu_oai_dense_mlp(
        model_config=model_cfg,
        intermediate_size=intermediate,
    )
    # Under ADP the gate_up_proj and down_proj must be replicated:
    # in_features and out_features keep their full size and the
    # Linear-internal tp_size is 1.
    assert mlp.gate_up_proj.in_features == hidden
    assert mlp.gate_up_proj.out_features == 2 * intermediate, (
        "ADP gate_up_proj must be full-width (replicated), not sharded by the global TP size"
    )
    assert mlp.gate_up_proj.tp_size == 1
    assert mlp.down_proj.in_features == intermediate, (
        "ADP down_proj must be full-width (replicated), not ROW-sharded across the global TP group"
    )
    assert mlp.down_proj.out_features == hidden
    assert mlp.down_proj.tp_size == 1
    assert mlp.down_proj.reduce_output is False, (
        "ADP down_proj must skip the cross-rank all-reduce; otherwise it "
        "mixes outputs across independent rank-local token sets"
    )


# ---------------------------------------------------------------------------
# Fused SwiGLU-OAI numeric equivalence
# ---------------------------------------------------------------------------
#
# The dense MLP and MoE shared expert express swigluoai as plain SwiGLU with
# (alpha, beta, limit) so it routes through the fused silu_and_mul kernel.


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="fused silu_and_mul Triton kernel requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_minimax_m3_swiglu_oai_fused_matches_reference(dtype):
    """Fused silu_and_mul with (alpha, beta, limit) matches the eager reference.

    Also checks that alpha=1 and beta=0 recover plain SwiGLU.
    """
    from tensorrt_llm._torch.modules.swiglu import swiglu

    torch.manual_seed(0)
    alpha, limit = 1.702, 7.0
    # Wide range so both clamp branches (gate upper, up symmetric) are hit.
    gate_up = torch.randn(64, 2 * 128, device="cuda", dtype=dtype) * 6.0

    ref = _minimax_m3_swiglu_oai(gate_up, alpha=alpha, limit=limit)
    fused = swiglu(gate_up, swiglu_alpha=alpha, swiglu_beta=1.0, swiglu_limit=limit)

    assert fused.shape == ref.shape
    assert fused.dtype == gate_up.dtype
    # fp32 accumulation inside the kernel; loose tol for bf16 rounding.
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(fused.float(), ref.float(), atol=atol, rtol=1e-2)

    # alpha=1 / beta=0 reduces to plain SwiGLU: silu(gate_clamped) * up_clamped.
    gate, up = gate_up.chunk(2, dim=-1)
    gate_c = gate.clamp(max=limit)
    up_c = up.clamp(min=-limit, max=limit)
    plain_ref = torch.nn.functional.silu(gate_c) * up_c
    plain = swiglu(gate_up, swiglu_limit=limit)
    torch.testing.assert_close(plain.float(), plain_ref.float(), atol=atol, rtol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "libraries,available,extra_pages_only,use_native",
    [
        ("flashinfer_trtllm_gen,fallback", True, False, True),
        ("fallback,flashinfer_trtllm_gen", True, False, False),
        ("fallback", True, False, False),
        ("flashinfer_trtllm_gen,fallback", False, False, False),
        # SM107: the library serves only extra page sizes; dense layers keep SDPA.
        ("flashinfer_trtllm_gen,fallback", True, True, False),
    ],
)
def test_minimax_m3_dense_backend_library_order(
    monkeypatch, libraries, available, extra_pages_only, use_native
):
    from tensorrt_llm.bindings import DataType

    monkeypatch.setenv("TLLM_FMHA_LIBS", libraries)
    legacy = object()
    native = verify_instance(
        SimpleNamespace(
            skip_correction_threshold=0.0,
            support_fused_qkv=TrtllmAttention.support_fused_qkv,
        ),
        "tensorrt_llm._torch.attention.backends.trtllm:TrtllmAttention",
        members=("skip_correction_threshold", "support_fused_qkv"),
    )
    construct = create_autospec(TrtllmAttention, return_value=native)
    monkeypatch.setattr(modeling_minimaxm3, "TrtllmAttention", construct)

    @mock_target(
        "tensorrt_llm._torch.models.modeling_minimaxm3:FlashInferTrtllmGenFmha.is_environment_available"
    )
    @classmethod
    def is_environment_available(cls) -> bool:
        return available

    monkeypatch.setattr(
        modeling_minimaxm3.FlashInferTrtllmGenFmha,
        "is_environment_available",
        is_environment_available,
    )

    @mock_target(
        "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen:FlashInferTrtllmGenFmha._is_available"
    )
    @classmethod
    def _is_available(cls, attn: TrtllmAttention) -> bool:
        return available

    monkeypatch.setattr(
        modeling_minimaxm3.FlashInferTrtllmGenFmha,
        "_is_available",
        _is_available,
    )
    monkeypatch.setattr(
        modeling_minimaxm3,
        "get_sm_version",
        (lambda: 107 if extra_pages_only else 100),
    )
    layer = SimpleNamespace(
        attn=legacy,
        layer_idx=0,
        num_heads=8,
        head_dim=128,
        num_key_value_heads=1,
        quant_config=None,
        q_scaling=1.0,
        support_fused_qkv=False,
        main_kv_is_fp8=False,
        main_kv_is_nvfp4=False,
    )
    MiniMaxM3Attention._init_native_dense_attention(
        (layer),
        ModelConfig(skip_create_weights_in_init=True, sparse_attention_config=None),
    )
    assert layer.attn is (native if use_native else legacy)
    assert layer.support_fused_qkv is use_native
    if libraries == "flashinfer_trtllm_gen,fallback" and available and not extra_pages_only:
        construct.assert_called_once()
        assert construct.call_args.kwargs["pos_embd_params"] is None
    else:
        construct.assert_not_called()

    if not use_native:
        return

    # Quantized caches retain SDPA even when the native library is available.
    for fp8, nvfp4 in ((True, False), (False, True)):
        layer.attn = legacy
        layer.main_kv_is_fp8, layer.main_kv_is_nvfp4 = fp8, nvfp4
        construct.reset_mock()
        MiniMaxM3Attention._init_native_dense_attention(
            (layer),
            ModelConfig(skip_create_weights_in_init=True, sparse_attention_config=None),
        )
        assert layer.attn is legacy
        construct.assert_not_called()
    layer.main_kv_is_fp8 = layer.main_kv_is_nvfp4 = False

    # Exercise native forward up to FMHA selection and execution.
    backend = TrtllmAttention.__new__(TrtllmAttention)
    backend.sparse_params = None
    backend.is_mla_enable = False
    backend.num_heads = layer.num_heads
    backend.num_kv_heads = layer.num_key_value_heads
    backend.head_dim = layer.head_dim
    backend.layer_idx = 0
    backend.local_layer_idx = 0
    backend.kv_scale_orig_quant = None
    backend.kv_scale_quant_orig = None
    backend.print_skip_softmax_stat = False
    backend._ensure_rope_table_size = mock_target(
        "tensorrt_llm._torch.attention.backends.trtllm:TrtllmAttention._ensure_rope_table_size",
        bound=True,
    )(lambda required_max_positions: None)

    attn_metadata = object.__new__(TrtllmAttentionMetadata)
    lengths = torch.tensor([2], dtype=torch.int32)
    attn_metadata._seq_lens = attn_metadata._seq_lens_kv = lengths
    attn_metadata.kv_lens_runtime = attn_metadata.kv_lens_cuda_runtime = lengths
    attn_metadata.prompt_lens_cuda_runtime = attn_metadata.prompt_lens_cpu_runtime = lengths
    attn_metadata.host_request_types_runtime = torch.zeros(1, dtype=torch.int32)
    attn_metadata.cu_q_seqlens = attn_metadata.cu_kv_seqlens = torch.tensor(
        [0, 2], dtype=torch.int32
    )
    attn_metadata.num_contexts = 1
    attn_metadata.num_generations = 0
    attn_metadata.enable_flash_mla = False
    attn_metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    attn_metadata.spec_decoding_bl_tree_mask = None
    attn_metadata.max_context_q_len_override = None
    attn_metadata.kv_cache_manager = SimpleNamespace(
        dtype=DataType.BF16, max_attention_window_vec=[128], max_seq_len=128
    )
    verify_instance(
        attn_metadata,
        "tensorrt_llm._torch.attention.backends.trtllm:TrtllmAttentionMetadata",
        members=(
            "_seq_lens",
            "_seq_lens_kv",
            "kv_lens_runtime",
            "kv_lens_cuda_runtime",
            "prompt_lens_cuda_runtime",
            "prompt_lens_cpu_runtime",
            "host_request_types_runtime",
            "cu_q_seqlens",
            "cu_kv_seqlens",
            "num_contexts",
            "num_generations",
            "enable_flash_mla",
            "spec_bl_tree_first_sparse_mask_offset_kv",
            "spec_decoding_bl_tree_mask",
            "max_context_q_len_override",
            "kv_cache_manager",
        ),
    )
    query = torch.randn(2, layer.num_heads * layer.head_dim, dtype=torch.bfloat16)
    k = torch.randn(2, layer.num_key_value_heads * layer.head_dim, dtype=query.dtype)
    v = torch.randn_like(k)
    output = torch.full_like(query, 19)

    expected_qkv = torch.cat((query, k, v), dim=-1)

    @mock_target(
        "tensorrt_llm._torch.attention.backends.fmha.phased:PhasedFmha.forward", bound=True
    )
    def check_forward(
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        assert metadata is attn_metadata
        assert k is v is None
        assert forward_args.is_fused_qkv and forward_args.update_kv_cache
        assert forward_args.output is output
        torch.testing.assert_close(q, expected_qkv)
        forward_args.output.copy_(query)

    kernel = Mock()
    kernel.forward = Mock(side_effect=check_forward)
    kernel.supports_workspace_reclamation = (
        modeling_minimaxm3.FlashInferTrtllmGenFmha.supports_workspace_reclamation
    )
    verify_instance(
        kernel,
        "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen:FlashInferTrtllmGenFmha",
        members=("forward", "supports_workspace_reclamation"),
    )

    @mock_target(
        "tensorrt_llm._torch.attention.backends.fmha.manager:FmhaManager.select", bound=True
    )
    def select_fmha(
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha:
        return kernel

    select = Mock(side_effect=select_fmha)
    backend._fmha_manager = verify_instance(
        SimpleNamespace(select=select),
        "tensorrt_llm._torch.attention.backends.fmha.manager:FmhaManager",
        members=("select",),
    )
    verify_instance(
        backend,
        "tensorrt_llm._torch.attention.backends.trtllm:TrtllmAttention",
        members=(
            "sparse_params",
            "is_mla_enable",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "layer_idx",
            "local_layer_idx",
            "kv_scale_orig_quant",
            "kv_scale_quant_orig",
            "print_skip_softmax_stat",
            "_ensure_rope_table_size",
            "_fmha_manager",
        ),
    )
    layer.attn = backend
    layer.is_sparse_attention_layer = False
    result = MiniMaxM3Attention._dispatch_attention_backend(
        (layer),
        query,
        k,
        v,
        None,
        None,
        attn_metadata,
        output,
    )
    assert result is output
    torch.testing.assert_close(output, query)
    kernel.forward.assert_called_once()
    select.assert_called_once()

    # Reject a mismatched manager before invoking native attention or writing output.
    for dtype in (DataType.FP8, DataType.NVFP4):
        attn_metadata.kv_cache_manager.dtype = dtype
        with pytest.raises(
            ValueError, match="model quantization config and KV cache manager disagree"
        ):
            MiniMaxM3Attention._dispatch_attention_backend(
                (layer),
                query,
                k,
                v,
                None,
                None,
                attn_metadata,
                output,
            )
    kernel.forward.assert_called_once()
    torch.testing.assert_close(output, query)


# ---------------------------------------------------------------------------
# Compressed-tensors NVFP4 MoE packaging: CUDA loading and forward checks
# ---------------------------------------------------------------------------
#
# The references below are written from the checkpoint format (E4M3 / UE8M0 /
# E2M1 definitions) without calling TensorRT-LLM quantizers.

_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _relative_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))


def _cosine(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    )


def _mxfp8_dequant(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """E4M3 weight times 2**(UE8M0 - 127) per 32 input channels."""
    exponent = scale_inv.float().repeat_interleave(32, dim=1) - 127.0
    return weight.float() * torch.exp2(exponent)


@pytest.mark.gpu
@skip_pre_blackwell
@skip_blackwell_geforce
def test_packaged_index_projection_keeps_mxfp8_scales_per_tp4_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """index_q/k_proj load as MXFP8 with each rank's scale rows next to its weight rows.

    Every index-Q head gets its own scale exponent, so a scale row that lands
    on another head's weights changes the output by powers of two; index-K is
    replicated on every rank with all of its scale rows.
    """
    import tensorrt_llm._torch.distributed as distributed

    # Simulate each rank on one GPU; COLUMN projections need no collective.
    monkeypatch.setattr(
        distributed,
        "AllReduce",
        (lambda **_kwargs: nn.Identity()),
    )
    torch.manual_seed(0)
    hidden, index_dim, index_heads, tp_size = 256, 32, 4, 4
    head_exponents = torch.tensor([127, 123, 130, 125], dtype=torch.int32)
    q_weight = (torch.randn(index_heads * index_dim, hidden) * 2).to(torch.float8_e4m3fn)
    q_scale = (
        head_exponents.repeat_interleave(index_dim)[:, None]
        + torch.randint(-1, 2, (index_heads * index_dim, hidden // 32))
    ).to(torch.uint8)
    k_weight = (torch.randn(index_dim, hidden) * 2).to(torch.float8_e4m3fn)
    k_scale = torch.randint(121, 129, (index_dim, hidden // 32)).to(torch.uint8)
    x = torch.randn(48, hidden, device="cuda", dtype=torch.bfloat16)
    ref_q = x.float() @ _mxfp8_dequant(q_weight, q_scale).cuda().T
    ref_k = x.float() @ _mxfp8_dequant(k_weight, k_scale).cuda().T
    mxfp8 = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)

    for rank in range(tp_size):
        text_cfg, model_cfg = _make_attention_test_config()
        text_cfg.hidden_size = hidden
        text_cfg.num_attention_heads = 8
        text_cfg.num_key_value_heads = 4
        text_cfg.sparse_attention_config["sparse_num_index_heads"] = index_heads
        model_cfg.mapping = Mapping(world_size=tp_size, rank=rank, tp_size=tp_size)
        model_cfg.quant_config_dict = {
            "model.layers.3.self_attn.index_q_proj": mxfp8,
            "model.layers.3.self_attn.index_k_proj": mxfp8,
        }
        attn = MiniMaxM3Attention(
            model_config=model_cfg,
            layer_idx=3,
            is_sparse_attention_layer=True,
            disable_index_value=True,
        )
        proj = attn.index_qk_proj
        # The enclosing model's __post_init__ applies the per-layer entries.
        named = [("model.layers.3.self_attn.index_qk_proj", proj)]
        apply_layerwise_quant_config(model_cfg, iter(named))
        apply_quant_config_exclude_modules(model_cfg, iter(named))
        assert proj.quant_config.quant_algo == QuantAlgo.MXFP8
        proj.create_weights()
        assert type(proj.quant_method).__name__ == "MXFP8LinearMethod"
        proj.cuda()

        layer = nn.Module()
        layer.self_attn = attn
        _load_index_qk_proj_weights(
            layer,
            {
                "self_attn.index_q_proj.weight": q_weight,
                "self_attn.index_q_proj.weight_scale_inv": q_scale,
                "self_attn.index_k_proj.weight": k_weight,
                "self_attn.index_k_proj.weight_scale_inv": k_scale,
            },
        )
        rows = slice(rank * index_dim, (rank + 1) * index_dim)
        expected_weight = torch.cat([q_weight[rows], k_weight]).view(torch.uint8).cuda()
        assert torch.equal(proj.weight.view(torch.uint8), expected_weight)
        expected_scale = torch.cat([q_scale[rows], k_scale]).cuda()
        if proj.quant_method.use_cutlass:
            expected_scale = torch.ops.trtllm.block_scale_interleave(expected_scale)
        assert torch.equal(proj.weight_scale.view(torch.uint8).flatten(), expected_scale.flatten())

        out = proj(x)
        ref = torch.cat([ref_q[:, rows], ref_k], dim=1)
        # Dynamic per-token MXFP8 activations cost ~1% relative error; a scale
        # row on the wrong head is off by at least a factor of two.
        assert _relative_l2(out, ref) < 0.05, rank
        assert _cosine(out, ref) > 0.998, rank


def _e2m1_values(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [rows, K/2] bytes (even element in the low nibble) to float32 [rows, K]."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    magnitude = torch.tensor(_E2M1_GRID, device=packed.device)[codes & 0x7]
    return torch.where(codes >= 8, -magnitude, magnitude)


def _round_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the E2M1 grid, ties to the even code, saturating at 6."""
    grid = torch.tensor(_E2M1_GRID, device=x.device)
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    magnitude = x.abs()
    index = torch.bucketize(magnitude, bounds)
    index = index + torch.isin(magnitude, bounds[[1, 3, 5]]).long()
    return torch.copysign(grid[index], x)


def _nvfp4_activation(x: torch.Tensor, global_scale: float = 1.0) -> torch.Tensor:
    """Quantize-dequantize with 16-element E4M3 block scales and a static global scale."""
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    scale = blocks.abs().amax(-1, keepdim=True) * (1.0 / 6.0) * global_scale
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = torch.where(scale > 0, blocks * (global_scale / scale), torch.zeros_like(blocks))
    return (_round_to_e2m1(scaled) * scale / global_scale).reshape(x.shape)


@pytest.mark.gpu
@skip_pre_blackwell
def test_packaged_nvfp4_experts_load_and_run_on_cutlass() -> None:
    """Packed experts reach the CUTLASS NVFP4 path intact and compute the static recipe.

    Each expert has its own global scales, so a dropped scale or a wrong
    expert assignment is visible in the output. The FC1 input is quantized
    with the static input scale, the FC1 results round to BF16, the FC2 input
    is quantized from that BF16 activation and the routing weights apply in
    the finalize.
    """
    from tensorrt_llm._torch.moe.fused_moe import SwigluBiasActivation, create_moe
    from tensorrt_llm.quantization.utils.fp4_utils import float4_sf_dtype

    torch.manual_seed(0)
    num_experts, top_k, hidden, inter, tokens = 8, 2, 256, 256, 24
    prefix = "language_model.model.layers.3.block_sparse_moe.experts"
    generator = torch.Generator().manual_seed(1)
    checkpoint = {}
    for e in range(num_experts):
        for proj, rows, cols, global_scale in (
            ("w1", inter, hidden, 50.0 + 7.0 * e),
            ("w3", inter, hidden, 50.0 + 7.0 * e),
            ("w2", hidden, inter, 60.0 + 5.0 * e),
        ):
            name = f"{prefix}.{e}.{proj}"
            checkpoint[f"{name}.weight_packed"] = torch.randint(
                0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator
            )
            checkpoint[f"{name}.weight_scale"] = (
                torch.rand(rows, cols // 16, generator=generator) * 2 + 0.25
            ).to(torch.float8_e4m3fn)
            checkpoint[f"{name}.weight_global_scale"] = torch.tensor(global_scale)
            checkpoint[f"{name}.input_global_scale"] = torch.tensor(1.0)

    _, layer_quant_config = _expand_packaged_quant_config(_packaged_vl_config())
    pretrained = _make_packaged_text_config()
    pretrained.num_local_experts = num_experts
    pretrained.hidden_size = hidden
    pretrained.intermediate_size = inter
    pretrained.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=pretrained,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
        quant_config_dict=layer_quant_config,
        moe_backend="CUTLASS",
        max_num_tokens=256,
    )
    bias = torch.randn(num_experts, device="cuda") * 0.1
    routing = MiniMaxM3MoeRoutingMethod(
        top_k=top_k,
        num_experts=num_experts,
        callable_e_score_correction_bias=lambda: bias,
        routed_scaling_factor=2.0,
    )
    moe = create_moe(
        routing_method=routing,
        num_experts=num_experts,
        model_config=model_config,
        layer_idx=3,
        override_quant_config=MiniMaxM3MoE._get_experts_quant_config(model_config, 3),
        activation=SwigluBiasActivation(gate_sigmoid_scale=1.702, linear_offset=1.0, clamp=7.0),
        allow_backend_degradation=False,
    )
    backend = moe.backend
    assert type(backend).__name__ == "TrtllmCutlassNvfp4Impl"
    translated = convert_compressed_tensors_nvfp4_weights(dict(checkpoint))
    module_weights = {
        key[len(prefix) + 1 :]: value
        for key, value in translated.items()
        if key.startswith(prefix + ".")
    }
    with torch.device("cuda"):
        moe.create_weights()
        assert type(backend.quant_method).__name__ == "NVFP4CutlassFusedMoEMethod"
        moe.load_weights([module_weights])
        moe.post_load_weights()

    # Static input scales of 1.0 stay 1.0; alphas are the reciprocal weight global scales.
    assert backend.fc31_input_scale.item() == 1.0 and backend.fc2_input_scale.item() == 1.0
    experts = []
    for e in range(num_experts):
        source = {
            proj: (
                checkpoint[f"{prefix}.{e}.{proj}.weight_packed"],
                checkpoint[f"{prefix}.{e}.{proj}.weight_scale"],
                torch.reciprocal(checkpoint[f"{prefix}.{e}.{proj}.weight_global_scale"]).item(),
            )
            for proj in ("w1", "w2", "w3")
        }
        assert torch.equal(
            backend.w3_w1_weight[e].view(torch.uint8),
            torch.cat([source["w3"][0], source["w1"][0]]).cuda(),
        )
        assert torch.equal(backend.w2_weight[e].view(torch.uint8), source["w2"][0].cuda())
        expected_fc31_scale = torch.ops.trtllm.block_scale_interleave(
            torch.cat([source["w3"][1], source["w1"][1]]).cuda().view(float4_sf_dtype)
        )
        assert torch.equal(
            backend.w3_w1_weight_scale[e].view(torch.uint8).flatten(),
            expected_fc31_scale.view(torch.uint8).flatten(),
        )
        expected_fc2_scale = torch.ops.trtllm.block_scale_interleave(
            source["w2"][1].cuda().view(float4_sf_dtype)
        )
        assert torch.equal(
            backend.w2_weight_scale[e].view(torch.uint8).flatten(),
            expected_fc2_scale.view(torch.uint8).flatten(),
        )
        alphas = (source["w1"][2], source["w3"][2], source["w2"][2])
        # The alpha is 1 / (input_scale * (1 / weight_scale_2)): within one ulp.
        for alpha, golden in (
            (backend.fc31_alpha[e].item(), source["w1"][2]),
            (backend.fc2_alpha[e].item(), source["w2"][2]),
        ):
            assert abs(alpha - golden) <= 2**-23 * golden, (e, alpha, golden)
        # Dequantized FP4 weights without the global scale (exact in FP32), and that scale.
        experts.append(
            (
                tuple(
                    _e2m1_values(w).cuda() * s.float().cuda().repeat_interleave(16, dim=1)
                    for w, s, _ in (source["w1"], source["w3"], source["w2"])
                ),
                alphas,
            )
        )

    def gemm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """FP32 rounding of the FP64 sum of exactly representable products."""
        return (a.double() @ w.double().T).float()

    def reference(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Static unit FC1 scale; BF16 FC1 results; FC2 input quantized from its
        BF16 cast; routing weights in the finalize."""
        scores = torch.sigmoid(logits.float())
        ids = torch.topk(scores + bias, top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 2.0
        x_q = _nvfp4_activation(x)
        slots = torch.zeros(x.shape[0], top_k, hidden, device="cuda")
        for e, ((w1, w3, w2), (a1, a3, a2)) in enumerate(experts):
            rows, slot = (ids == e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            acc1, acc3 = gemm(x_q[rows], w1), gemm(x_q[rows], w3)
            w = weights[rows, slot, None]
            gate = (acc1 * a1).bfloat16().float().clamp(max=7.0)
            up = (acc3 * a3).bfloat16().float().clamp(-7.0, 7.0)
            act = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).bfloat16().float()
            y = (gemm(_nvfp4_activation(act), w2) * a2).bfloat16().float()
            slots[rows, slot] = y * w
        out = torch.zeros(x.shape[0], hidden, device="cuda")
        for j in range(top_k):
            out = out + slots[:, j]
        return out

    def forward(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return moe(x, logits, all_rank_num_tokens=[tokens], use_dp_padding=False)

    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(tokens, num_experts, device="cuda")
    with torch.inference_mode():
        out = forward(x, logits)
    ref = reference(x, logits)
    assert torch.isfinite(out).all()
    # Same recipe on both sides; the remainder is accumulation order and the
    # BF16 rounding of the GEMM outputs.
    assert _relative_l2(out, ref) < 0.02
    assert _cosine(out, ref) > 0.999


def _stub_minimax_m3_attention_construction(
    monkeypatch: pytest.MonkeyPatch, *, is_neox: bool = True
) -> Mock:
    """Keep the M3 constructor real while removing generic GPU setup and projection allocation."""

    def initialize_attention(self: nn.Module, **kwargs: Any) -> None:
        nn.Module.__init__(self)
        config = kwargs["config"]
        self.pos_embd_params = SimpleNamespace(rope=kwargs["pos_embd_params"].rope, is_neox=is_neox)
        self.rotary_emb = object()
        self.head_dim = config.pretrained_config.head_dim
        self.qkv_proj = nn.Module()
        self.qkv_proj.mapping = config.mapping

    def make_linear(*args: Any, **kwargs: Any) -> nn.Module:
        projection = nn.Module()
        projection.quant_config = kwargs["quant_config"]
        return projection

    monkeypatch.setattr(modeling_minimaxm3.Attention, "__init__", initialize_attention)
    monkeypatch.setattr(torch.cuda, "Stream", (lambda: None))
    monkeypatch.setattr(torch.cuda, "Event", (lambda: None))
    monkeypatch.setattr(torch.cuda, "current_device", (lambda: 0))
    projection_factory = Mock(side_effect=make_linear)
    monkeypatch.setattr(
        modeling_minimaxm3,
        "Linear",
        (projection_factory),
    )
    return projection_factory


@pytest.mark.cpu_only
def test_minimax_m3_index_projection_declares_its_checkpoint_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """index_qk_proj starts unquantized and names its checkpoint parts for the quantization passes."""
    _, model_config = _make_fused_qk_norm_rope_test_config()
    projection_factory = _stub_minimax_m3_attention_construction(monkeypatch)
    layer = MiniMaxM3Attention(
        model_config=model_config,
        layer_idx=3,
        is_sparse_attention_layer=True,
        disable_index_value=True,
    )
    projection_factory.assert_called_once()
    assert projection_factory.call_args.kwargs["quant_config"] is None
    assert layer.index_qk_proj.fused_checkpoint_names == ("index_q_proj", "index_k_proj")
    assert fused_checkpoint_names(
        layer.index_qk_proj, "model.layers.3.self_attn.index_qk_proj"
    ) == ["model.layers.3.self_attn.index_q_proj", "model.layers.3.self_attn.index_k_proj"]


def _dense_sdpa_decode_reference(q, k_ctx, v_ctx, seq_lens, num_kv_heads, head_dim):
    """Per-request GQA decode via explicit ``repeat_interleave`` (pre-#18872 math).

    ``q`` is ``[batch, num_heads * head_dim]``; ``k_ctx`` / ``v_ctx`` are
    ``[batch, max_len, num_kv_heads, head_dim]`` holding each request's full
    context, valid for positions ``< seq_lens[b]``.
    """
    batch = q.shape[0]
    num_heads = q.shape[1] // head_dim
    group = num_heads // num_kv_heads
    out = torch.empty_like(q, dtype=torch.float32)
    for b in range(batch):
        n = int(seq_lens[b])
        q_b = q[b].view(num_heads, 1, head_dim).float()  # [H, 1, d]
        k_b = k_ctx[b, :n].float().repeat_interleave(group, dim=1).transpose(0, 1)  # [H, n, d]
        v_b = v_ctx[b, :n].float().repeat_interleave(group, dim=1).transpose(0, 1)
        o_b = torch.nn.functional.scaled_dot_product_attention(q_b, k_b, v_b)  # [H, 1, d]
        out[b] = o_b.reshape(-1)
    return out


@pytest.mark.skipif(not _has_cuda(), reason="dense SDPA decode runs on the CUDA KV pool")
@pytest.mark.parametrize("num_kv_heads", [1, 2, 4])
@pytest.mark.parametrize("group", [1, 4])
def test_minimax_m3_sdpa_dense_decode_matches_repeat_interleave_reference(num_kv_heads, group):
    """The decode branch of ``_sdpa_dense_attention_core`` matches plain GQA math.

    Covers ``group > 1``, ``num_kv_heads > 1`` and a batch with mixed
    ``seq_lens`` (shorter rows padded out to ``max_k``), so a head-order or
    mask-broadcast mistake in the GQA-into-query-axis fold shows up here even
    though it would not move throughput (NVBug 6877539).
    """
    torch.manual_seed(0)
    device, dtype = torch.device("cuda"), torch.bfloat16
    head_dim, tokens_per_block = 64, 4
    num_heads = num_kv_heads * group
    seq_lens = torch.tensor([5, 1, 11, 8], dtype=torch.int32)  # mixed; max 11 -> 3 blocks
    batch, max_len = int(seq_lens.numel()), int(seq_lens.max())
    blocks_per_req = -(-max_len // tokens_per_block)

    # Requests own scattered, non-contiguous pages so a gather or slot mix-up
    # cannot pass by accident.
    num_pages = batch * blocks_per_req + 3
    pages = torch.randperm(num_pages)[: batch * blocks_per_req].view(batch, blocks_per_req)
    pos = torch.arange(blocks_per_req * tokens_per_block)
    req_to_token = (
        pages[:, pos // tokens_per_block] * tokens_per_block + pos % tokens_per_block
    ).to(device=device, dtype=torch.int32)

    k_ctx = torch.randn(batch, max_len, num_kv_heads, head_dim, device=device, dtype=dtype)
    v_ctx = torch.randn_like(k_ctx)
    # Pool layout [num_pages, kv_factor, tokens_per_block, num_kv_heads, head_dim].
    # Fill every unused slot with garbage: the seq_lens mask must hide it.
    kv_pool = (
        torch.randn(
            num_pages, 2, tokens_per_block, num_kv_heads, head_dim, device=device, dtype=dtype
        )
        * 50
    )
    for b in range(batch):
        n = int(seq_lens[b])
        slots = req_to_token[b, : n - 1].long()  # context before this decode step
        page, within = slots // tokens_per_block, slots % tokens_per_block
        kv_pool[page, 0, within] = k_ctx[b, : n - 1]
        kv_pool[page, 1, within] = v_ctx[b, : n - 1]
    # The new token's K/V arrives through ``k`` / ``v`` and is written by the method.
    out_cache_loc = torch.stack(
        [req_to_token[b, int(seq_lens[b]) - 1] for b in range(batch)]
    ).long()
    k_new = k_ctx[torch.arange(batch), seq_lens.long() - 1].reshape(batch, -1)
    v_new = v_ctx[torch.arange(batch), seq_lens.long() - 1].reshape(batch, -1)
    q = torch.randn(batch, num_heads * head_dim, device=device, dtype=dtype)

    layer = SimpleNamespace(
        layer_idx=0, num_heads=num_heads, num_key_value_heads=num_kv_heads, head_dim=head_dim
    )
    m3_meta = SimpleNamespace(
        slot_ids=torch.arange(batch, device=device, dtype=torch.int32),
        req_to_token=req_to_token,
        seq_lens=seq_lens.to(device),
        max_seqlen_k=max_len,
        is_prefill=False,
    )
    attn_metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(get_buffers=lambda layer_idx: kv_pool),
        minimax_m3={"metadata": m3_meta, "out_cache_loc": out_cache_loc},
        is_cuda_graph=False,
        max_seq_len=max_len,
    )
    output = torch.empty(batch, num_heads * head_dim, device=device, dtype=dtype)

    MiniMaxM3Attention._sdpa_dense_attention_core(
        (layer),
        q,
        k_new,
        v_new,
        (attn_metadata),
        output,
    )

    ref = _dense_sdpa_decode_reference(q, k_ctx, v_ctx, seq_lens, num_kv_heads, head_dim)
    torch.testing.assert_close(output.float(), ref, atol=2e-2, rtol=2e-2)
