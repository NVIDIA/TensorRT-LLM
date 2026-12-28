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
"""MX post-transform qualification tests for the DeepSeek-V4 root on SM90.

DeepSeek-V4 runs its own sparse attention, hash routing in its first layers,
hyper-connections, and MXFP4 routed experts beside FP8 block-scale weights. On
SM90 every tensor has its final layout after the load, so a staged receiver
needs only the root's `setup_aliases()` wiring.
"""

import functools
import json
import struct
from pathlib import Path
from typing import Callable

import pytest
import torch
from torch import nn
from utils.post_transform_qualification import (
    AllReduceStub,
    PostTransformQualificationCase,
    assert_every_parameter_was_loaded,
    assert_post_transform_lifecycle_equivalent,
    keep_factory_parameters,
    module_state_snapshot,
    mx_canonical_parameter_catalog,
)
from utils.util import skip_no_hopper, skip_pre_hopper

import tensorrt_llm.mapping as mapping_mod
from tensorrt_llm._torch import distributed as distributed_mod
from tensorrt_llm._torch import model_config as model_config_mod
from tensorrt_llm._torch.model_config import _DEEPSEEK_V4_ROUTED_EXPERT_WEIGHT, ModelConfig
from tensorrt_llm._torch.models import modeling_deepseekv3 as modeling_deepseekv3_mod
from tensorrt_llm._torch.models import modeling_deepseekv4 as modeling_deepseekv4_mod
from tensorrt_llm._torch.models import modeling_deepseekv41 as modeling_deepseekv41_mod
from tensorrt_llm._torch.models.checkpoints import model_hooks as model_hooks_mod
from tensorrt_llm._torch.models.checkpoints.mx import model_loading as mx_loading_mod
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.weight_sharing import (
    DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
    PostTransformConfigIdentity,
    PostTransformProfile,
    PostTransformQualificationDecision,
    PostTransformQualificationReason,
    PostTransformRuntimeConfig,
    PostTransformTransferScope,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.models.modeling_utils import QuantAlgo

_PROFILE_ID = "deepseek-v4-for-causal-lm-mxfp4-sm90-cutlass-target-v1"
_CONFIG_IDENTITY = PostTransformConfigIdentity("DeepseekV4ForCausalLM", "deepseek_v4")
# The compression ratios that DeepSeek-V4-Flash declares for its first four
# layers: 0 means no compression, 4 adds a compressor and an indexer, and 128
# adds only a compressor.
_COMPRESS_RATIOS = (0, 0, 4, 128)
_NUM_LAYERS = len(_COMPRESS_RATIOS)
_INDEXER_LAYER = 2
# Layers 0 to 2 route each token by a hash table; layer 3 routes by score.
_NUM_HASH_LAYERS = 3
_SCORE_ROUTED_LAYER = 3
# The routing kernel needs the 256 routed experts of the real checkpoints.
_NUM_EXPERTS = 256
_TOP_K = 6
_HC_MULT = 4
_FP8_BLOCK_SIZE = 128
_MXFP4_GROUP_SIZE = 32
# The CUTLASS W4A16 MXFP4 GEMM reads the UE8M0 scales of 128 input values together.
_MXFP4_SCALE_INTERLEAVE = 128 // _MXFP4_GROUP_SIZE
# Each layer's link to the next layer's input norm, its hyper-connection deferral,
# and its post-MoE norm fusion. With fused hyper-connections, the config default,
# every layer but the last defers its MoE post-mapping into the next layer.
_WIRED_LAYERS = ((1, True, False), (2, True, False), (3, True, False), (None, False, False))


class _UnqualifiedDeepseekV4ForCausalLM(modeling_deepseekv4_mod.DeepseekV4ForCausalLM):
    """Subclass that must not inherit the exact-root DeepSeek-V4 profile."""


def _config_dict(**overrides: object) -> dict[str, object]:
    """Tiny four-layer `config.json` with the DeepSeek-V4-Flash attention and routing geometry.

    The config keeps the MLA head dimensions, the indexer, and the 256 routed
    experts of DeepSeek-V4-Flash. It also keeps the compression ratios and hash
    routing of the first four layers, and the quantization config. The hidden
    size, head count, LoRA ranks, vocabulary, and expert width are small.
    """
    values: dict[str, object] = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": 256,
        "hidden_size": 512,
        "moe_intermediate_size": 256,
        "num_hidden_layers": _NUM_LAYERS,
        "num_nextn_predict_layers": 0,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 256,
        "o_groups": 2,
        "o_lora_rank": 256,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 512,
        "sliding_window": 128,
        "compress_ratios": list(_COMPRESS_RATIOS),
        "compress_rope_theta": 160000,
        "num_hash_layers": _NUM_HASH_LAYERS,
        "n_routed_experts": _NUM_EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": _TOP_K,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "swiglu_limit": 10.0,
        "hc_mult": _HC_MULT,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 65536,
        "rope_theta": 10000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "expert_dtype": "fp4",
        # The quantization config that DeepSeek-V4-Flash declares.
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [_FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE],
        },
    }
    values.update(overrides)
    return values


def _write_checkpoint_metadata(directory: Path) -> Path:
    """Write the tiny `config.json` and the routed-expert header that `ModelConfig` reads.

    `ModelConfig.from_pretrained()` detects the routed-expert format from the
    SafeTensors header of the first expert weight: a 2-D I8 tensor holds MXFP4.
    The shard holds only that header; the producer loads its tensors from
    `_native_state_dict()` instead.
    """
    directory.mkdir(parents=True, exist_ok=True)
    config = _config_dict()
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shard = "model-00001-of-00001.safetensors"
    header = {
        _DEEPSEEK_V4_ROUTED_EXPERT_WEIGHT: {
            "dtype": "I8",
            "shape": [config["moe_intermediate_size"], config["hidden_size"] // 2],
            "data_offsets": [0, 0],
        }
    }
    payload = json.dumps(header).encode("utf-8")
    (directory / shard).write_bytes(struct.pack("<Q", len(payload)) + payload)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {_DEEPSEEK_V4_ROUTED_EXPERT_WEIGHT: shard}}), encoding="utf-8"
    )
    return directory


@pytest.fixture(scope="module")
def checkpoint_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_checkpoint_metadata(tmp_path_factory.mktemp("deepseek_v4"))


@pytest.fixture(scope="module", autouse=True)
def _release_native_state_dict():
    yield
    _build_native_state_dict.cache_clear()


def _model_config(
    checkpoint_dir: Path, *, tp_size: int = 1, rank: int = 0, moe_ep_size: int = -1
) -> ModelConfig:
    """Build the model config that a production load of the tiny checkpoint resolves.

    On SM90 the LLM API forces the `fp8_ds_mla` KV cache and records it as an
    FP8 KV cache quantization, which this config repeats.
    """
    model_config = ModelConfig.from_pretrained(
        str(checkpoint_dir),
        mapping=mapping_mod.Mapping(
            world_size=tp_size, rank=rank, tp_size=tp_size, moe_ep_size=moe_ep_size
        ),
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
        max_num_tokens=16,
        max_seq_len=64,
        skip_create_weights_in_init=True,
    )
    model_config.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
    return model_config


def _tiny_model(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: Path,
    *,
    model_class: type[nn.Module] = modeling_deepseekv4_mod.DeepseekV4ForCausalLM,
    tp_size: int = 1,
    rank: int = 0,
    moe_ep_size: int = -1,
    filled: bool = True,
) -> nn.Module:
    """Build the tiny DeepSeek-V4 model on CUDA with deterministic weights.

    `moe_ep_size=2` at `tp_size=2` selects the MoE-EP partition; the default
    leaves MoE TP equal to TP. TP=2 builds one rank of the group with the
    collectives stubbed out. The unit activation scales of the
    dynamic-activation checkpoint keep their value. `TRTLLM_MHC_ENABLE_FUSED_HC`
    is cleared, so the layers keep the fused hyper-connections of the config.
    """
    monkeypatch.delenv("TRTLLM_MHC_ENABLE_FUSED_HC", raising=False)
    if tp_size > 1:
        monkeypatch.setattr(mapping_mod, "mpi_disabled", lambda: False)
        monkeypatch.setattr(distributed_mod, "AllReduce", AllReduceStub)
        monkeypatch.setattr(modeling_deepseekv4_mod, "AllReduce", AllReduceStub)
        monkeypatch.setattr(modeling_deepseekv4_mod, "MoEAllReduce", AllReduceStub)
        monkeypatch.setattr(modeling_deepseekv4_mod, "can_access_peer", lambda _mapping: False)
    model = model_class(
        _model_config(checkpoint_dir, tp_size=tp_size, rank=rank, moe_ep_size=moe_ep_size)
    ).cuda()
    if filled:
        with torch.no_grad():
            for index, (name, parameter) in enumerate(model.named_parameters()):
                if name.endswith("input_scale"):
                    continue
                values = torch.arange(
                    parameter.numel(), dtype=torch.float32, device=parameter.device
                ).reshape(parameter.shape)
                # Centered on zero, so no positive checkpoint tensor can equal it.
                parameter.copy_(((((values + index) % 17) - 8) / 64).to(parameter.dtype))
    return model


def _positive(shape: tuple[int, ...], index: int, divisor: float) -> torch.Tensor:
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    return ((values + index) % 17 + 1) / divisor


def _fp8_weight(shape: tuple[int, int], index: int) -> torch.Tensor:
    return _positive(shape, index, 16).to(torch.float8_e4m3fn)


def _e8m0_scale(shape: tuple[int, int], index: int) -> torch.Tensor:
    """Powers of two from 1/16 to 1/2, the UE8M0 block scales of the checkpoint.

    The exponent changes from row to row, from block to block, and from one group
    of four blocks to the next. So a scale layout that leaves out a permutation of
    rows or blocks changes the bytes.
    """
    rows, blocks = shape
    row = torch.arange(rows).unsqueeze(1)
    block = torch.arange(blocks).unsqueeze(0)
    exponent = (row + block + block // _MXFP4_SCALE_INTERLEAVE + index) % 4 + 1
    return torch.exp2(-exponent.to(torch.float32)).to(torch.float8_e8m0fnu)


def _packed_fp4(shape: tuple[int, int], index: int) -> torch.Tensor:
    """Two FP4 (E2M1) values per byte, never both zero."""
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.int64).reshape(shape)
    return ((values + index) % 15 + 1).to(torch.int8)


def _native_state_dict() -> dict[str, torch.Tensor]:
    """Return the tiny config's tensors in DeepSeek-V4's own checkpoint layout.

    FP8 Linears store E4M3 weights with UE8M0 block scales. Routed experts
    store packed MXFP4 weights with UE8M0 scales per 32 values. The hash-routed
    layers store their `tid2eid` table. Every value is positive, so no loaded
    tensor can equal the factory's fill, which is centered on zero. Each call
    returns a new copy of tensors that are built once.
    """
    return {name: tensor.clone() for name, tensor in _build_native_state_dict().items()}


@functools.cache
def _build_native_state_dict() -> dict[str, torch.Tensor]:
    config = _config_dict()
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    head_dim = config["head_dim"]
    q_lora = config["q_lora_rank"]
    o_groups = config["o_groups"]
    o_lora = config["o_lora_rank"]
    inter = config["moe_intermediate_size"]
    vocab = config["vocab_size"]
    index_heads = config["index_n_heads"]
    index_head_dim = config["index_head_dim"]
    hc_rows = _HC_MULT * (2 + _HC_MULT)
    fp8_shapes: dict[str, tuple[int, int]] = {}
    bf16_shapes: dict[str, tuple[int, ...]] = {
        "embed.weight": (vocab, hidden),
        "head.weight": (vocab, hidden),
        "norm.weight": (hidden,),
    }
    fp32_shapes: dict[str, tuple[int, ...]] = {
        "hc_head_fn": (_HC_MULT, _HC_MULT * hidden),
        "hc_head_base": (_HC_MULT,),
        "hc_head_scale": (1,),
    }
    for layer, ratio in enumerate(_COMPRESS_RATIOS):
        prefix = f"layers.{layer}."
        attention = prefix + "attn."
        fp8_shapes |= {
            attention + "wq_a": (q_lora, hidden),
            attention + "wkv": (head_dim, hidden),
            attention + "wq_b": (heads * head_dim, q_lora),
            attention + "wo_a": (o_groups * o_lora, heads * head_dim // o_groups),
            attention + "wo_b": (hidden, o_groups * o_lora),
            prefix + "ffn.shared_experts.w1": (inter, hidden),
            prefix + "ffn.shared_experts.w3": (inter, hidden),
            prefix + "ffn.shared_experts.w2": (hidden, inter),
        }
        bf16_shapes |= {
            attention + "q_norm.weight": (q_lora,),
            attention + "kv_norm.weight": (head_dim,),
            prefix + "attn_norm.weight": (hidden,),
            prefix + "ffn_norm.weight": (hidden,),
            prefix + "ffn.gate.weight": (_NUM_EXPERTS, hidden),
        }
        fp32_shapes[attention + "attn_sink"] = (heads,)
        for site in ("attn", "ffn"):
            fp32_shapes |= {
                f"{prefix}hc_{site}_fn": (hc_rows, _HC_MULT * hidden),
                f"{prefix}hc_{site}_base": (hc_rows,),
                f"{prefix}hc_{site}_scale": (3,),
            }
        if ratio > 1:
            # Compression ratio 4 overlaps its windows, which doubles the state.
            state_dim = 2 * head_dim if ratio == 4 else head_dim
            bf16_shapes |= {
                attention + "compressor.wkv.weight": (state_dim, hidden),
                attention + "compressor.wgate.weight": (state_dim, hidden),
                attention + "compressor.norm.weight": (head_dim,),
            }
            fp32_shapes[attention + "compressor.ape"] = (ratio, state_dim)
        if ratio == 4:
            index_state_dim = 2 * index_head_dim
            indexer = attention + "indexer."
            fp8_shapes[indexer + "wq_b"] = (index_heads * index_head_dim, q_lora)
            bf16_shapes |= {
                indexer + "weights_proj.weight": (index_heads, hidden),
                indexer + "compressor.wkv.weight": (index_state_dim, hidden),
                indexer + "compressor.wgate.weight": (index_state_dim, hidden),
                indexer + "compressor.norm.weight": (index_head_dim,),
            }
            fp32_shapes[indexer + "compressor.ape"] = (ratio, index_state_dim)
        if layer >= _NUM_HASH_LAYERS:
            fp32_shapes[prefix + "ffn.gate.bias"] = (_NUM_EXPERTS,)
    state_dict: dict[str, torch.Tensor] = {}
    for index, (name, shape) in enumerate(bf16_shapes.items()):
        state_dict[name] = _positive(shape, index, 256).to(torch.bfloat16)
    for index, (name, shape) in enumerate(fp32_shapes.items()):
        state_dict[name] = _positive(shape, index, 64)
    for index, (name, shape) in enumerate(fp8_shapes.items()):
        state_dict[name + ".weight"] = _fp8_weight(shape, index)
        state_dict[name + ".scale"] = _e8m0_scale(
            (-(-shape[0] // _FP8_BLOCK_SIZE), -(-shape[1] // _FP8_BLOCK_SIZE)), index
        )
    tokens = torch.arange(vocab).unsqueeze(1)
    slots = torch.arange(_TOP_K).unsqueeze(0)
    for layer in range(_NUM_HASH_LAYERS):
        # Six distinct experts per token, since 37 is coprime to 256.
        state_dict[f"layers.{layer}.ffn.gate.tid2eid"] = (
            tokens * 7 + slots * 37 + layer
        ) % _NUM_EXPERTS
    for layer in range(_NUM_LAYERS):
        for expert in range(_NUM_EXPERTS):
            prefix = f"layers.{layer}.ffn.experts.{expert}."
            # Each projection gets its own values, so swapped w1 and w3 rows differ.
            for projection_index, (projection, (rows, columns)) in enumerate(
                (("w1", (inter, hidden)), ("w3", (inter, hidden)), ("w2", (hidden, inter)))
            ):
                index = 3 * (layer * _NUM_EXPERTS + expert) + projection_index
                state_dict[prefix + projection + ".weight"] = _packed_fp4(
                    (rows, columns // 2), index
                )
                state_dict[prefix + projection + ".scale"] = _e8m0_scale(
                    (rows, columns // _MXFP4_GROUP_SIZE), index
                )
    return state_dict


def _native_checkpoint_loader(
    state_dict: dict[str, torch.Tensor],
) -> Callable[[nn.Module], None]:
    """Return a `prepare_producer` hook that runs the real `DeepseekV4WeightLoader`."""

    def _load(model: nn.Module) -> None:
        model.load_weights(dict(state_dict))

    return _load


def _qualify(model: nn.Module) -> PostTransformQualificationDecision:
    return mx_loading_mod.qualify_post_transform_profile(
        model,
        config_identity=_CONFIG_IDENTITY,
        speculative_mode=None,
        loads_draft_weights=False,
    )


def _qualify_registry(
    runtime_config: PostTransformRuntimeConfig,
    *,
    root_model_class: type[nn.Module] = modeling_deepseekv4_mod.DeepseekV4ForCausalLM,
    architecture: str = "DeepseekV4ForCausalLM",
    model_type: str = "deepseek_v4",
    speculative_mode: str | None = None,
) -> PostTransformQualificationDecision:
    return mx_loading_mod.MX_POST_TRANSFORM_PROFILE_REGISTRY.qualify(
        root_model_class=root_model_class,
        architecture=architecture,
        model_type=model_type,
        speculative_mode=speculative_mode,
        protocol_version=mx_loading_mod.MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
        transfer_scope=PostTransformTransferScope.TARGET_MODEL,
        runtime_config=runtime_config,
    )


def _profile() -> PostTransformProfile:
    (profile,) = (
        candidate
        for candidate in mx_loading_mod.MX_POST_TRANSFORM_PROFILE_REGISTRY.profiles
        if candidate.profile_id == _PROFILE_ID
    )
    return profile


def _runtime_config(**overrides: object) -> PostTransformRuntimeConfig:
    """The realized runtime config of the qualified tiny model at TP1 on SM90, with overrides."""
    values = {
        "dtype": "bfloat16",
        "quant_algorithm": QuantAlgo.FP8_BLOCK_SCALES.value,
        "kv_cache_quant_algorithm": QuantAlgo.FP8.value,
        "layerwise_quantization": True,
        "force_dynamic_quantization": False,
        "lora_enabled": False,
        "sparse_attention_enabled": True,
        "attention_backend": "TRTLLM",
        "moe_backend": "CUTLASS",
        "tp_size": 1,
        "pp_size": 1,
        "cp_size": 1,
        "moe_tp_size": 1,
        "moe_ep_size": 1,
        "moe_cluster_size": 1,
        "attention_tp_size": 1,
        "attention_cp_size": 1,
        "attention_dp": False,
        "multi_node": False,
        "tied_word_embeddings": False,
        "rope_type": "yarn",
        "rope_fusion": True,
        "sliding_window": None,
        "sm_version": 90,
        "weight_block_size": (_FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE),
        # Defaults of DeepseekV4Config that the model never reads.
        "first_k_dense_replace": 3,
        "moe_layer_freq": 1,
        "sparse_attention_algorithm": "deepseek_v4",
        "layerwise_quant_algorithm": QuantAlgo.W4A16_MXFP4.value,
    }
    values.update(overrides)
    return PostTransformRuntimeConfig(**values)


def _layer_wiring(model: nn.Module) -> tuple[tuple[object, ...], ...]:
    """Each decoder layer's link to the next layer and its hyper-connection deferral."""
    layers = model.model.layers
    input_norms = {id(layer.input_layernorm): index for index, layer in enumerate(layers)}
    return tuple(
        (
            None
            if layer.next_layer_layernorm is None
            else input_norms.get(id(layer.next_layer_layernorm), "other"),
            layer.defer_post_mapping,
            layer.fusion_config.POST_MOE_FUSION,
        )
        for layer in layers
    )


def _layout_state(model: nn.Module) -> dict[str, object]:
    layers = model.model.layers
    attention = layers[_INDEXER_LAYER].self_attn
    indexer = attention.indexer
    moe = layers[_SCORE_ROUTED_LAYER].mlp
    backend = moe.experts.backend
    return {
        "attention_type": type(attention).__name__,
        "rope_fusion": attention.rope_fusion,
        "fp8_linear_scale_dtypes": {
            module.weight_scale.dtype
            for module in model.modules()
            if isinstance(module, Linear) and module.weight.dtype == torch.float8_e4m3fn
        },
        "kv_a_proj": (
            attention.kv_a_proj_with_mqa.weight.dtype,
            tuple(attention.kv_a_proj_with_mqa.weight.shape),
            tuple(attention.kv_a_proj_with_mqa.weight_scale.shape),
        ),
        "q_b_proj": (attention.q_b_proj.weight.dtype, tuple(attention.q_b_proj.weight.shape)),
        "o_a_proj": (attention.o_a_proj.dtype, tuple(attention.o_a_proj.shape)),
        "o_a_proj_scale": (attention.o_a_proj_scale.dtype, tuple(attention.o_a_proj_scale.shape)),
        "o_b_proj": (attention.o_b_proj.weight.dtype, tuple(attention.o_b_proj.weight.shape)),
        "layer_compressors": tuple(layer.self_attn.compressor is not None for layer in layers),
        "layer_indexers": tuple(layer.self_attn.indexer is not None for layer in layers),
        "compressor_wkv_gate": (
            attention.compressor.wkv_gate.weight.dtype,
            tuple(attention.compressor.wkv_gate.weight.shape),
        ),
        "indexer_wq_b": (indexer.wq_b.weight.dtype, tuple(indexer.wq_b.weight.shape)),
        "indexer_weights_proj": (
            indexer.weights_proj.weight.dtype,
            tuple(indexer.weights_proj.weight.shape),
        ),
        "indexer_fused_wk_wp_weight": indexer._fused_wk_wp_weight,
        "hash_tables": tuple(
            (layer.mlp.gate.tid2eid.dtype, tuple(layer.mlp.gate.tid2eid.shape))
            for layer in layers[:_NUM_HASH_LAYERS]
        ),
        "router_bias_dtype": moe.gate.e_score_correction_bias.dtype,
        "shared_experts_type": type(moe.shared_experts).__name__,
        "experts_type": type(moe.experts).__name__,
        "backend_type": type(backend).__name__,
        "backend_id": type(backend).descriptor.identity.canonical(),
        "quant_method_type": type(backend.quant_method).__name__,
        "w3_w1_weight": (backend.w3_w1_weight.dtype, tuple(backend.w3_w1_weight.shape)),
        "w2_weight": (backend.w2_weight.dtype, tuple(backend.w2_weight.shape)),
        "fc31_weight_scale": (
            backend.fc31_weight_scale.dtype,
            tuple(backend.fc31_weight_scale.shape),
        ),
        "fc2_weight_scale": (backend.fc2_weight_scale.dtype, tuple(backend.fc2_weight_scale.shape)),
        "attn_sinks": tuple(
            (layer.self_attn.attn_sink.dtype, tuple(layer.self_attn.attn_sink.shape))
            for layer in layers
        ),
        "initial_local_expert_ids": tuple(backend.initial_local_expert_ids),
        "layer_load_balancer": backend.layer_load_balancer,
        "wiring": _layer_wiring(model),
        "tied_lm_head": model.lm_head.weight is model.model.embed_tokens.weight,
    }


def _pattern(model: nn.Module, *shape: int) -> torch.Tensor:
    """Fixed bf16 values in `[-0.5, 0.5]` on the model's device."""
    values = torch.arange(
        torch.Size(shape).numel(), dtype=torch.float32, device=model.lm_head.weight.device
    ).reshape(shape)
    return (((values % 17) - 8) / 17).to(torch.bfloat16)


def _embedding_logits(model: nn.Module) -> torch.Tensor:
    token_ids = torch.arange(8, device=model.lm_head.weight.device)
    return model.lm_head(model.model.embed_tokens(token_ids))


def _fp8_attention_projection_output(model: nn.Module) -> list[torch.Tensor]:
    """The FP8 block-scale GEMMs of the fused `q_a`/`kv_a`, `q_b`, and `o_b` projections."""
    outputs = []
    for layer in model.model.layers:
        attention = layer.self_attn
        outputs.append(attention.kv_a_proj_with_mqa(_pattern(model, 3, model.config.hidden_size)))
        outputs.append(attention.q_b_proj(_pattern(model, 3, model.config.q_lora_rank)))
        outputs.append(attention.o_b_proj(_pattern(model, 3, attention.o_b_proj.in_features)))
    return outputs


def _grouped_output_projection(model: nn.Module) -> list[torch.Tensor]:
    """The BF16 `o_a_proj` that projects each output group, applied per group."""
    outputs = []
    for layer in model.model.layers:
        o_a_proj = layer.self_attn.o_a_proj
        groups, _rank, width = o_a_proj.shape
        outputs.append(torch.einsum("gtw,grw->gtr", _pattern(model, groups, 3, width), o_a_proj))
    return outputs


def _compressor_and_indexer_output(model: nn.Module) -> list[torch.Tensor]:
    """The compressors' fused `wkv`/`wgate` projections and the indexer's projections."""
    hidden_states = _pattern(model, 3, model.config.hidden_size)
    outputs = []
    for layer in model.model.layers:
        attention = layer.self_attn
        if attention.compressor is not None:
            outputs.append(attention.compressor.wkv_gate(hidden_states))
        indexer = attention.indexer
        if indexer is not None:
            outputs.append(indexer.compressor.wkv_gate(hidden_states))
            outputs.append(indexer.wq_b(_pattern(model, 3, model.config.q_lora_rank)))
            outputs.append(indexer.weights_proj(hidden_states))
    return outputs


def _router_output(model: nn.Module) -> tuple[torch.Tensor, ...]:
    """Router logits and decisions of a hash-routed layer and a score-routed layer."""
    hidden_states = _pattern(model, 3, model.config.hidden_size)
    token_ids = torch.tensor([0, 5, 17], dtype=torch.int32, device=hidden_states.device)
    hashed_gate = model.model.layers[0].mlp.gate
    scored_gate = model.model.layers[_SCORE_ROUTED_LAYER].mlp.gate
    hashed_logits = hashed_gate(hidden_states)
    scored_logits = scored_gate(hidden_states)
    return (
        hashed_logits,
        *hashed_gate.apply(hashed_logits, token_ids),
        scored_logits,
        *scored_gate.apply(scored_logits),
    )


def _shared_experts_output(model: nn.Module) -> torch.Tensor:
    return model.model.layers[_SCORE_ROUTED_LAYER].mlp.shared_experts(
        _pattern(model, 3, model.config.hidden_size)
    )


def _routed_expert_output(model: nn.Module) -> torch.Tensor:
    """Run the score-routed layer's routed experts on fixed hidden states.

    The synthetic router logits favor a different six experts for each token.
    These experts spread over both halves of the experts, so both ranks of the
    MoE-EP partition do work. Under MoE TP or EP the result is this rank's
    partial sum.
    """
    hidden_states = _pattern(model, 3, model.config.hidden_size)
    router_logits = torch.zeros(3, _NUM_EXPERTS, dtype=torch.float32, device=hidden_states.device)
    for token, first_expert in enumerate((0, 125, 250)):
        for slot in range(_TOP_K):
            router_logits[token, (first_expert + 3 * slot) % _NUM_EXPERTS] = 8.0 - slot
    output = model.model.layers[_SCORE_ROUTED_LAYER].mlp.experts(
        hidden_states, router_logits, use_dp_padding=False
    )
    torch.cuda.synchronize()
    return output


# The embedding and LM head of a simulated TP2 rank gather across ranks, which
# a single process cannot run, so only TP1 probes them.
_TP2_OUTPUT_PROBES = (
    ("fp8-attention-projections", _fp8_attention_projection_output),
    ("grouped-output-projection", _grouped_output_projection),
    ("compressors-and-indexer", _compressor_and_indexer_output),
    ("router", _router_output),
    ("shared-experts", _shared_experts_output),
    ("routed-experts", _routed_expert_output),
)
_TP1_OUTPUT_PROBES = (("embedding-logits", _embedding_logits), *_TP2_OUTPUT_PROBES)


def _interleaved_scales(*scales: torch.Tensor) -> torch.Tensor:
    """Stack UE8M0 scales [rows, k // 32] in the layout of the CUTLASS W4A16 MXFP4 GEMM.

    The GEMM reads the scales of each 128 input values side by side.
    """
    stacked = torch.cat([scale.view(torch.uint8) for scale in scales])
    rows, blocks = stacked.shape
    return (
        stacked.reshape(rows, blocks // _MXFP4_SCALE_INTERLEAVE, _MXFP4_SCALE_INTERLEAVE)
        .permute(1, 0, 2)
        .reshape(blocks // _MXFP4_SCALE_INTERLEAVE, rows * _MXFP4_SCALE_INTERLEAVE)
    )


def _assert_routed_expert_matches_checkpoint(model: nn.Module, expert: int) -> None:
    """Compare one routed expert of the score-routed layer with its checkpoint tensors.

    The loader stores the w3 rows before the w1 rows. It keeps the packed FP4
    bytes and interleaves the UE8M0 scales.
    """
    state_dict = _native_state_dict()
    prefix = f"layers.{_SCORE_ROUTED_LAYER}.ffn.experts.{expert}."
    backend = model.model.layers[_SCORE_ROUTED_LAYER].mlp.experts.backend
    expected = {
        "w3_w1_weight": torch.cat(
            [state_dict[prefix + "w3.weight"], state_dict[prefix + "w1.weight"]]
        ).view(torch.uint8),
        "w2_weight": state_dict[prefix + "w2.weight"].view(torch.uint8),
        "fc31_weight_scale": _interleaved_scales(
            state_dict[prefix + "w3.scale"], state_dict[prefix + "w1.scale"]
        ),
        "fc2_weight_scale": _interleaved_scales(state_dict[prefix + "w2.scale"]),
    }
    # The checkpoint scales differ across rows and blocks, so the scales without the
    # interleave permutation differ from the expected layout.
    for name, scales in (
        ("fc31_weight_scale", ("w3.scale", "w1.scale")),
        ("fc2_weight_scale", ("w2.scale",)),
    ):
        stacked = torch.cat([state_dict[prefix + scale].view(torch.uint8) for scale in scales])
        assert not torch.equal(stacked.reshape(expected[name].shape), expected[name]), name
    for name, expected_tensor in expected.items():
        loaded = getattr(backend, name)[expert].cpu()
        torch.testing.assert_close(
            loaded, expected_tensor, rtol=0, atol=0, msg=lambda message: f"{name}: {message}"
        )


def _without_activation_scales(factory_parameters: dict[str, torch.Tensor]) -> dict:
    """Drop the unit activation scales, which a dynamic-activation checkpoint never writes."""
    return {
        name: parameter
        for name, parameter in factory_parameters.items()
        if not name.endswith("input_scale")
    }


def _lifecycle_case(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: Path,
    *,
    tp_size: int = 1,
    rank: int = 0,
    moe_ep_size: int = -1,
) -> tuple[PostTransformQualificationCase, dict[str, torch.Tensor]]:
    prepare_producer, factory_parameters = keep_factory_parameters(
        _native_checkpoint_loader(_native_state_dict())
    )

    def factory(
        model_class: type[nn.Module] = modeling_deepseekv4_mod.DeepseekV4ForCausalLM,
        filled: bool = True,
    ) -> nn.Module:
        return _tiny_model(
            monkeypatch,
            checkpoint_dir,
            model_class=model_class,
            tp_size=tp_size,
            rank=rank,
            moe_ep_size=moe_ep_size,
            filled=filled,
        )

    case = PostTransformQualificationCase(
        profile_id=_PROFILE_ID,
        model_factory=factory,
        # The negative control is only qualified, so it needs no weights.
        unqualified_model_factory=lambda: factory(_UnqualifiedDeepseekV4ForCausalLM, filled=False),
        qualify_model=_qualify,
        state_probes=(
            ("layout", _layout_state),
            ("module-state", module_state_snapshot),
        ),
        output_probes=_TP1_OUTPUT_PROBES if tp_size == 1 else _TP2_OUTPUT_PROBES,
        prepare_producer=prepare_producer,
    )
    return case, factory_parameters


@skip_no_hopper
def test_deepseek_v4_profile_qualifies_full_staged_lifecycle(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """A staged receiver matches a producer that ran the real `DeepseekV4WeightLoader`.

    The producer loads a state dict in DeepSeek-V4's own layout through the
    production key remap and loader, then runs every post-load hook. The
    receiver gets only the producer's tensors and the staged finalization
    walks.
    """
    case, factory_parameters = _lifecycle_case(monkeypatch, checkpoint_dir)

    producer, receiver = assert_post_transform_lifecycle_equivalent(case)

    assert_every_parameter_was_loaded(producer, _without_activation_scales(factory_parameters))
    assert (
        PostTransformRuntimeConfig.from_model_config(
            producer.model_config, model=producer, sm_version=get_sm_version()
        )
        == _runtime_config()
    )
    decision = _qualify(receiver)
    assert decision.transform_abi_id == DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1
    config = _config_dict()
    hidden = config["hidden_size"]
    inter = config["moe_intermediate_size"]
    head_dim = config["head_dim"]
    layout = _layout_state(producer)
    assert layout["layer_compressors"] == (False, False, True, True)
    assert layout["layer_indexers"] == (False, False, True, False)
    assert layout["indexer_fused_wk_wp_weight"] is None
    # Every FP8 Linear keeps E4M3 weights with FP32 block scales.
    assert layout["fp8_linear_scale_dtypes"] == {torch.float32}
    assert layout["kv_a_proj"][0] == torch.float8_e4m3fn
    assert layout["o_a_proj"][0] == torch.bfloat16
    # The ratio-4 compressor overlaps its windows: `wkv` and `wgate` each have 2 * head_dim rows.
    assert layout["compressor_wkv_gate"] == (torch.bfloat16, (4 * head_dim, hidden))
    assert layout["indexer_weights_proj"] == (
        torch.bfloat16,
        (config["index_n_heads"], hidden),
    )
    heads = config["num_attention_heads"]
    assert layout["attn_sinks"] == ((torch.float32, (heads,)),) * _NUM_LAYERS
    assert layout["hash_tables"] == ((torch.int32, (config["vocab_size"], _TOP_K)),) * 3
    assert layout["router_bias_dtype"] == torch.float32
    assert layout["backend_type"] == "TrtllmCutlassW4a16Mxfp4Impl"
    assert layout["backend_id"] == "trtllm.cutlass.grouped_gemm.w4a16_mxfp4"
    assert layout["quant_method_type"] == "WFP4A16FusedMoEMethod"
    # Two FP4 values per byte.
    assert layout["w3_w1_weight"] == (torch.uint8, (_NUM_EXPERTS, 2 * inter, hidden // 2))
    assert layout["w2_weight"] == (torch.uint8, (_NUM_EXPERTS, hidden, inter // 2))
    # UE8M0 bytes, with the scales of each 128 input values side by side.
    assert layout["fc31_weight_scale"] == (
        torch.uint8,
        (_NUM_EXPERTS, hidden // 128, 2 * inter * _MXFP4_SCALE_INTERLEAVE),
    )
    assert layout["fc2_weight_scale"] == (
        torch.uint8,
        (_NUM_EXPERTS, inter // 128, hidden * _MXFP4_SCALE_INTERLEAVE),
    )
    assert layout["initial_local_expert_ids"] == tuple(range(_NUM_EXPERTS))
    assert layout["layer_load_balancer"] is None
    assert layout["tied_lm_head"] is False
    assert layout["wiring"] == _WIRED_LAYERS
    _assert_routed_expert_matches_checkpoint(producer, expert=_NUM_EXPERTS // 2 + 1)


@skip_no_hopper
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "moe_ep_size, moe_tp_size",
    [pytest.param(-1, 2, id="moe-tp2"), pytest.param(2, 1, id="moe-ep2")],
)
def test_deepseek_v4_profile_qualifies_tp2_rank_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: Path,
    rank: int,
    moe_ep_size: int,
    moe_tp_size: int,
) -> None:
    """Each simulated TP2 rank's staged receiver matches its producer that ran the real load."""
    case, factory_parameters = _lifecycle_case(
        monkeypatch, checkpoint_dir, tp_size=2, rank=rank, moe_ep_size=moe_ep_size
    )

    producer, _receiver = assert_post_transform_lifecycle_equivalent(case)

    assert_every_parameter_was_loaded(producer, _without_activation_scales(factory_parameters))
    resolved_moe_ep_size = 2 // moe_tp_size
    assert PostTransformRuntimeConfig.from_model_config(
        producer.model_config, model=producer, sm_version=get_sm_version()
    ) == _runtime_config(
        tp_size=2,
        moe_tp_size=moe_tp_size,
        moe_ep_size=resolved_moe_ep_size,
        attention_tp_size=2,
    )
    config = _config_dict()
    hidden = config["hidden_size"]
    local_experts = _NUM_EXPERTS // resolved_moe_ep_size
    local_inter = config["moe_intermediate_size"] // moe_tp_size
    layout = _layout_state(producer)
    assert layout["w3_w1_weight"] == (torch.uint8, (local_experts, 2 * local_inter, hidden // 2))
    assert layout["w2_weight"] == (torch.uint8, (local_experts, hidden, local_inter // 2))
    expert_rank = rank if resolved_moe_ep_size > 1 else 0
    assert layout["initial_local_expert_ids"] == tuple(
        range(expert_rank * local_experts, (expert_rank + 1) * local_experts)
    )
    # Each rank holds half of the output groups.
    assert layout["o_a_proj"][1][0] == config["o_groups"] // 2


@skip_no_hopper
def test_staged_deepseek_v4_finalization_preserves_mx_tensor_catalog(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """The routed-expert, hash-table, and hyper-connection tensors stay in the MX catalog.

    MX registers tensors after the receiver's alias preparation and publishes
    them after finalization. The catalog must not change in between, and it must
    match the producer's names, shapes, and dtypes.
    """
    producer = _tiny_model(monkeypatch, checkpoint_dir)
    _native_checkpoint_loader(_native_state_dict())(producer)
    model_hooks_mod.walk_full_post_load(producer)
    receiver = _tiny_model(monkeypatch, checkpoint_dir)

    model_hooks_mod.prepare_post_transform_receiver(receiver)
    registered_catalog = mx_canonical_parameter_catalog(receiver)
    model_hooks_mod.setup_aliases(receiver)
    model_hooks_mod.mark_weights_transformed(receiver)
    model_hooks_mod.walk_cache_state(receiver)
    published_catalog = mx_canonical_parameter_catalog(receiver)

    assert published_catalog == registered_catalog
    for layer in range(_NUM_LAYERS):
        prefix = f"model.layers.{layer}."
        assert {
            f"{prefix}self_attn.o_a_proj",
            f"{prefix}self_attn.attn_sink",
            f"{prefix}mlp.experts.backend.w3_w1_weight",
            f"{prefix}mlp.experts.backend.fc31_weight_scale",
            f"{prefix}hc_attn.fn",
            f"{prefix}hc_ffn.fn",
        } <= registered_catalog.keys()
    for layer in range(_NUM_HASH_LAYERS):
        assert f"model.layers.{layer}.mlp.gate.tid2eid" in registered_catalog
    producer_layout = {
        name: entry[1:] for name, entry in mx_canonical_parameter_catalog(producer).items()
    }
    assert {name: entry[1:] for name, entry in registered_catalog.items()} == producer_layout


@skip_pre_hopper
def test_mx_receiver_preparation_wires_deepseek_v4_layers_like_a_full_load(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """MX receiver preparation gives the decoder layers the wiring of a full post-load.

    The wiring reads no tensor values, so the root's `post_load_weights()` and a
    staged receiver's `setup_aliases()` build the same module tree without any
    weights loaded.
    """
    loaded = _tiny_model(monkeypatch, checkpoint_dir, filled=False)
    prepared = _tiny_model(monkeypatch, checkpoint_dir, filled=False)
    unwired = _layer_wiring(prepared)

    loaded.post_load_weights()
    model_hooks_mod.prepare_post_transform_receiver(prepared)

    assert unwired == ((None, False, False),) * _NUM_LAYERS
    assert _layer_wiring(loaded) == _WIRED_LAYERS
    assert _layer_wiring(prepared) == _WIRED_LAYERS


@skip_no_hopper
def test_native_load_after_mx_receiver_preparation_loads_every_parameter(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """A native load after MX receiver preparation loads every parameter, each from its own name.

    The ModelExpress client prepares the receiver before its RDMA transfer. If
    the transfer fails, it keeps the model for the native checkpoint load, which
    then runs on wired layers.
    """
    state_dict = _native_state_dict()
    for layer in range(_NUM_LAYERS):
        # Each layer's norm gets its own value, positive and not 1, so that a norm
        # that the load skips or takes from another layer fails the comparison.
        name = f"layers.{layer}.attn_norm.weight"
        state_dict[name] = torch.full_like(state_dict[name], (layer + 2) / 8)
    model = _tiny_model(monkeypatch, checkpoint_dir)
    model_hooks_mod.prepare_post_transform_receiver(model)
    load, factory_parameters = keep_factory_parameters(_native_checkpoint_loader(state_dict))

    load(model)
    model_hooks_mod.walk_full_post_load(model)

    assert_every_parameter_was_loaded(model, _without_activation_scales(factory_parameters))
    for layer, decoder_layer in enumerate(model.model.layers):
        norm = decoder_layer.input_layernorm.weight.detach().cpu()
        expected = state_dict[f"layers.{layer}.attn_norm.weight"].to(norm.dtype)
        torch.testing.assert_close(norm, expected, rtol=0, atol=0)


@skip_no_hopper
def test_a_layer_without_an_attention_sink_publishes_no_sink(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """A donor whose checkpoint lacks a layer's sink publishes no sink for that layer.

    A staged receiver keeps the sink that every layer allocates, so its tensor
    list cannot match such a donor, and the ModelExpress transfer falls back.
    """
    state_dict = _native_state_dict()
    del state_dict["layers.1.attn.attn_sink"]
    producer = _tiny_model(monkeypatch, checkpoint_dir, filled=False)
    receiver = _tiny_model(monkeypatch, checkpoint_dir, filled=False)

    _native_checkpoint_loader(state_dict)(producer)
    model_hooks_mod.prepare_post_transform_receiver(receiver)

    sinkless = producer.model.layers[1].self_attn
    assert sinkless.attn_sink is None
    assert sinkless.mqa.attn_sink is None
    for layer in (0, 2, 3):
        attention = producer.model.layers[layer].self_attn
        assert attention.mqa.attn_sink is attention.attn_sink is not None
    producer_names = mx_canonical_parameter_catalog(producer).keys()
    receiver_names = mx_canonical_parameter_catalog(receiver).keys()
    assert receiver_names ^ producer_names == {"model.layers.1.self_attn.attn_sink"}


@pytest.mark.cpu_only
def test_weight_loader_reaches_each_wired_norm_by_its_own_path() -> None:
    """The loader's module catalog keeps a wired norm under its `input_layernorm` path.

    `nn.Module.named_modules()` gives a shared module only under its first path,
    which is the previous layer's `next_layer_layernorm` once the layers are wired.
    """

    def layers() -> nn.Module:
        stack = nn.Module()
        stack.layers = nn.ModuleList()
        for _ in range(3):
            layer = nn.Module()
            layer.input_layernorm = nn.LayerNorm(4)
            stack.layers.append(layer)
        return stack

    unwired = layers()
    wired = layers()
    for layer, next_layer in zip(wired.layers[:-1], wired.layers[1:]):
        layer.next_layer_layernorm = next_layer.input_layernorm

    assert "layers.1.input_layernorm" not in dict(wired.named_modules())
    catalog = modeling_deepseekv4_mod._named_modules_by_canonical_path(wired)
    assert list(catalog) == list(dict(unwired.named_modules()))
    for index, layer in enumerate(wired.layers):
        assert catalog[f"layers.{index}.input_layernorm"] is layer.input_layernorm


@skip_pre_hopper
def test_deepseek_v4_indexer_keeps_no_derived_state(
    monkeypatch: pytest.MonkeyPatch, checkpoint_dir: Path
) -> None:
    """A staged receiver's derived-state walk builds no fused indexer projection.

    The donor's full post-load walk keeps none either, so both sides hold the
    same indexer state.
    """
    model = _tiny_model(monkeypatch, checkpoint_dir, filled=False)

    model_hooks_mod.walk_cache_state(model)

    indexers = [
        layer.self_attn.indexer
        for layer in model.model.layers
        if layer.self_attn.indexer is not None
    ]
    assert indexers
    assert all(indexer._fused_wk_wp_weight is None for indexer in indexers)


@pytest.mark.cpu_only
def test_deepseek_v4_profile_is_registered_for_the_exact_identity() -> None:
    profile = _profile()

    assert profile.root_model_class.class_name == "DeepseekV4ForCausalLM"
    assert (profile.architecture, profile.model_type) == ("DeepseekV4ForCausalLM", "deepseek_v4")
    assert profile.transform_abi_id == DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1
    assert profile.transfer_scope is PostTransformTransferScope.TARGET_MODEL
    assert profile.speculative_mode is None
    assert profile.supported_features == frozenset()
    decision = _qualify_registry(_runtime_config())
    assert decision.qualified
    assert decision.profile is profile


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "root_model_class, architecture, model_type, speculative_mode, expected_reason",
    [
        pytest.param(
            modeling_deepseekv41_mod.DeepseekV41ForCausalLM,
            "DeepseekV41ForCausalLM",
            "deepseek_v41",
            None,
            PostTransformQualificationReason.ROOT_MODEL_CLASS_NOT_REGISTERED,
            id="deepseek-v4.1",
        ),
        pytest.param(
            modeling_deepseekv3_mod.DeepseekV3ForCausalLM,
            "DeepseekV4ForCausalLM",
            "deepseek_v4",
            None,
            PostTransformQualificationReason.ARCHITECTURE_NOT_REGISTERED,
            id="deepseek-v3-root",
        ),
        pytest.param(
            modeling_deepseekv4_mod.DeepseekV4ForCausalLM,
            "DeepseekV4ForCausalLM",
            "deepseek_v4",
            "mtp",
            PostTransformQualificationReason.SPECULATIVE_MODE_NOT_REGISTERED,
            id="mtp",
        ),
    ],
)
def test_deepseek_v4_profile_rejects_other_identities(
    root_model_class: type[nn.Module],
    architecture: str,
    model_type: str,
    speculative_mode: str | None,
    expected_reason: PostTransformQualificationReason,
) -> None:
    decision = _qualify_registry(
        _runtime_config(),
        root_model_class=root_model_class,
        architecture=architecture,
        model_type=model_type,
        speculative_mode=speculative_mode,
    )

    assert not decision.qualified
    assert decision.reason is expected_reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides, expected_dimensions",
    [
        pytest.param({"sm_version": 100}, {"sm_version"}, id="blackwell"),
        pytest.param(
            {"layerwise_quant_algorithm": QuantAlgo.W4A8_MXFP4_MXFP8.value},
            {"layerwise_quant_algorithm"},
            id="w4a8-mxfp4-experts",
        ),
        pytest.param(
            {"layerwise_quantization": False, "layerwise_quant_algorithm": "none"},
            {"layerwise_quantization", "layerwise_quant_algorithm"},
            id="fp8-experts",
        ),
        pytest.param(
            {"kv_cache_quant_algorithm": "none"}, {"kv_cache_quant_algorithm"}, id="bf16-kv"
        ),
        pytest.param(
            {"sparse_attention_algorithm": "dsa"}, {"sparse_attention_algorithm"}, id="dsa"
        ),
        pytest.param({"moe_backend": "TRTLLM"}, {"moe_backend"}, id="trtllm-moe"),
        pytest.param({"rope_type": "default"}, {"rope_type"}, id="default-rope"),
        pytest.param({"attention_dp": True}, {"attention_dp"}, id="attention-dp"),
        pytest.param(
            {"tp_size": 4, "moe_tp_size": 4, "attention_tp_size": 4},
            {"tp_size", "moe_tp_size", "attention_tp_size"},
            id="tp4",
        ),
        pytest.param({"moe_cluster_size": 2}, {"moe_cluster_size"}, id="moe-cluster"),
    ],
)
def test_deepseek_v4_profile_rejects_unqualified_runtime_variants(
    overrides: dict[str, object], expected_dimensions: set[str]
) -> None:
    decision = _qualify_registry(_runtime_config(**overrides))

    assert not decision.qualified
    assert decision.reason is PostTransformQualificationReason.RUNTIME_CONFIG_NOT_SUPPORTED
    assert decision.unsupported_runtime_dimensions == frozenset(expected_dimensions)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"tp_size": 2, "moe_tp_size": 2, "attention_tp_size": 2}, id="moe-tp2"),
        pytest.param(
            {"tp_size": 2, "moe_tp_size": 1, "moe_ep_size": 2, "attention_tp_size": 2},
            id="moe-ep2",
        ),
    ],
)
def test_deepseek_v4_profile_admits_its_tp2_partitions(overrides: dict[str, object]) -> None:
    assert _qualify_registry(_runtime_config(**overrides)).qualified


@pytest.mark.cpu_only
def test_receiver_without_shards_resolves_the_producers_routed_experts_on_hopper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On SM90 `AUTO` runs the MXFP4 experts as CUTLASS W4A16, with or without weight shards.

    A ModelExpress receiver's checkpoint directory holds no weight shards. It
    reads the expert format from `config.json` and builds the producer's
    per-layer quant configs, so the runtime dimensions that they set match too.
    """
    monkeypatch.setattr(model_config_mod, "get_sm_version", lambda: 90)
    monkeypatch.setattr(model_config_mod, "is_sm_100f", lambda sm_version=None: False)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    producer_dir = _write_checkpoint_metadata(tmp_path / "producer")
    receiver_dir = _write_checkpoint_metadata(tmp_path / "receiver")
    for shard in receiver_dir.glob("*.safetensors"):
        shard.unlink()

    runtime_configs = []
    for directory in (producer_dir, receiver_dir):
        model_config = ModelConfig.from_pretrained(str(directory), moe_backend="AUTO")
        assert model_config.moe_backend == "CUTLASS"
        assert set(model_config.quant_config_dict) == {
            f"model.layers.{layer}.mlp.experts" for layer in range(_NUM_LAYERS)
        }
        for quant_config in model_config.quant_config_dict.values():
            assert quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
            assert quant_config.group_size == _MXFP4_GROUP_SIZE
        runtime_configs.append(
            PostTransformRuntimeConfig.from_model_config(model_config, sm_version=90)
        )

    assert runtime_configs[0] == runtime_configs[1]
    assert runtime_configs[1].layerwise_quantization is True
    assert runtime_configs[1].layerwise_quant_algorithm == QuantAlgo.W4A16_MXFP4.value
