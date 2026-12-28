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
"""Qualification tests for the ModelExpress profile of the Qwen4Exp vision-language root.

Qwen3.8-Flash-Next and Qwen4-35B-A3B both load as `Qwen4ExpForConditionalGeneration`.
A tiny four-layer root has three Gated DeltaNet layers, one QSA full-attention
layer, CUTLASS routed experts, hyper-connections, the PLE side path and a
one-block vision tower. Its producer loads a synthetic checkpoint through the
production weight mapper. The checkpoint inverts what the mapper does to each
tensor, so the producer gets the exact bytes that the test expects.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_model_loader_mx_qwen3_5_vl import (
    _derived_tensor_caches,
    _embedding_logits,
    _linear_outputs,
    _vision_patch_embed_output,
)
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

import tensorrt_llm.mapping as mapping_mod
from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._torch import distributed as distributed_mod
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_qwen3_next as modeling_qwen3_next_mod
from tensorrt_llm._torch.models import modeling_qwen4_exp as modeling_qwen4_exp_mod
from tensorrt_llm._torch.models.checkpoints import model_hooks as model_hooks_mod
from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import Qwen4ExpHfWeightMapper
from tensorrt_llm._torch.models.checkpoints.mx import model_loading as mx_loading_mod
from tensorrt_llm._torch.modules.qwen4_exp import ple as ple_mod
from tensorrt_llm._torch.pyexecutor import model_loader as model_loader_mod
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm._torch.weight_sharing import (
    QWEN3_5_MOE_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1,
    PostTransformConfigIdentity,
    PostTransformQualificationReason,
    PostTransformRuntimeConfig,
    PostTransformTransferScope,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy, LoadFormat, QSASparseAttentionConfig

_PROFILE_ID = "qwen4_exp-for-conditional-generation-bf16-cutlass-complete-v1"
# The identity that `ModelLoader` captures before construction. The config loader
# rewrites the `qwen4_moe` checkpoints of Qwen4-35B-A3B to this identity too.
_CONFIG_IDENTITY = PostTransformConfigIdentity("Qwen4ExpForConditionalGeneration", "qwen4_exp")
_MAX_NUM_TOKENS = 16
_NUM_EXPERTS = 8
_HIDDEN_SIZE = 128
_MOE_INTERMEDIATE_SIZE = 64
_SHARED_INTERMEDIATE_SIZE = 64
# PLE runs on decoder layer 1 (`ple_layer_ids` counts from 1), as in both checkpoints.
_PLE_LAYER = 1
_QSA_LAYER = 3

_requires_cutlass_bf16_moe = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 80,
    reason="the routed experts run through the SM80+ CUTLASS MoE leaf on CUDA",
)

# The admitted partitions above TP 1 as `(TP size, MoE EP size, MoE TP size, name)`;
# `moe_ep_size=-1` leaves MoE TP equal to TP.
_PARTITIONS = (
    (2, -1, 2, "moe-tp2"),
    (2, 2, 1, "moe-ep2"),
    (4, -1, 4, "moe-tp4"),
    (4, 2, 2, "moe-tp2-ep2"),
    (4, 4, 1, "moe-ep4"),
)
# The last rank of each admitted partition: it reads the rows, heads and experts at
# the highest offsets. `(TP size, rank, MoE EP size, MoE TP size)`.
_RANK_PARTITIONS = tuple(
    pytest.param(tp_size, tp_size - 1, moe_ep_size, moe_tp_size, id=f"tp{tp_size}-{name}")
    for tp_size, moe_ep_size, moe_tp_size, name in _PARTITIONS
)


def _tiny_text_config_dict() -> dict:
    """A four-layer Qwen4Exp text config whose head counts divide by TP 4."""
    return {
        "model_type": "qwen4_exp_text",
        "hidden_size": _HIDDEN_SIZE,
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "full_attention_interval": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "vocab_size": 1024,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "mamba_ssm_dtype": "float32",
        "num_experts": _NUM_EXPERTS,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": _MOE_INTERMEDIATE_SIZE,
        "shared_expert_intermediate_size": _SHARED_INTERMEDIATE_SIZE,
        "hidden_act": "silu",
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [_PLE_LAYER + 1],
        "ple_embed_dim": _HIDDEN_SIZE,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 2048,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 128,
        "output_gate_type": "sigmoid",
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 64,
        "indexer_compress_ratio": 4,
        "max_position_embeddings": 64,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        },
    }


def _tiny_config_dict(model_type: str = "qwen4_exp") -> dict:
    """The composite `config.json`; `qwen4_moe` is the model type of Qwen4-35B-A3B."""
    text_config = _tiny_text_config_dict()
    architecture = (
        "Qwen4MoeForConditionalGeneration"
        if model_type == "qwen4_moe"
        else "Qwen4ExpForConditionalGeneration"
    )
    text_config["model_type"] = f"{model_type}_text"
    return {
        "architectures": [architecture],
        "model_type": model_type,
        "text_config": text_config,
        "vision_config": {
            "model_type": model_type,
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": _HIDDEN_SIZE,
            "deepstack_visual_indexes": [],
        },
        "image_token_id": 1000,
        "video_token_id": 1001,
        "vision_start_token_id": 1002,
        "vision_end_token_id": 1003,
        "tie_word_embeddings": False,
    }


def _write_tiny_checkpoint_config(path: Path, model_type: str = "qwen4_exp") -> Path:
    """Write the tiny composite `config.json` into `path` and return `path`."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(_tiny_config_dict(model_type)), encoding="utf-8")
    return path


def _tiny_qwen4_exp_model(
    checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_class: type[nn.Module] = modeling_qwen4_exp_mod.Qwen4ExpForConditionalGeneration,
    tp_size: int = 1,
    rank: int = 0,
    moe_ep_size: int = -1,
    disable_mm_encoder: bool = False,
) -> nn.Module:
    """Build a tiny root through the production config loader on CUDA.

    The model's defaults turn on QSA, and the CUTLASS MoE backend is the one
    that the profile pins. `moe_ep_size` sets the MoE EP size, and MoE TP takes
    the rest of TP. Above TP 1 it builds one rank of the group with the
    collectives stubbed out.
    """
    if tp_size > 1:
        monkeypatch.setattr(mapping_mod, "mpi_disabled", lambda: False)
        for module in (distributed_mod, modeling_qwen3_next_mod, modeling_qwen4_exp_mod, ple_mod):
            monkeypatch.setattr(module, "AllReduce", AllReduceStub)
    model_config = ModelConfig.from_pretrained(
        str(checkpoint_dir),
        mapping=mapping_mod.Mapping(
            world_size=tp_size, rank=rank, tp_size=tp_size, moe_ep_size=moe_ep_size
        ),
        max_num_tokens=_MAX_NUM_TOKENS,
        max_seq_len=_MAX_NUM_TOKENS,
        moe_backend="CUTLASS",
        sparse_attention_config=QSASparseAttentionConfig(),
        disable_mm_encoder=disable_mm_encoder,
    )
    with torch.device("cuda"):
        model = model_class(model_config)
    # Distinct small values centered on zero, so a missed copy cannot pass by accident.
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            values = torch.arange(
                parameter.numel(), dtype=torch.float32, device=parameter.device
            ).reshape(parameter.shape)
            parameter.copy_((((values + index) % 17) - 8).to(parameter.dtype) / 64)
    return model


class _UnqualifiedQwen4ExpRoot(modeling_qwen4_exp_mod.Qwen4ExpForConditionalGeneration):
    """A subclass, which the registry does not name."""


def _checkpoint_state_dict(template: nn.Module) -> dict[str, torch.Tensor]:
    """The tiny checkpoint, in the layout of the Qwen4Exp checkpoints.

    Each tensor inverts what the weight mapper does to it, from the parameters
    of a TP 1 model. The text model is under `model.language_model.`: separate
    Gated DeltaNet projections, a 3D `conv1d`, separate Q/K/V and shared-expert
    projections, gate-first expert stacks, unpacked hyper-connection rows and a
    sharded PLE table. Every value is positive, so no loaded tensor can equal
    the factory's fill.
    """
    text_config = template.llm.model_config.pretrained_config
    key_dim = text_config.linear_key_head_dim * text_config.linear_num_key_heads
    value_dim = text_config.linear_value_head_dim * text_config.linear_num_value_heads
    num_value_heads = text_config.linear_num_value_heads
    q_rows = 2 * text_config.num_attention_heads * text_config.head_dim
    kv_rows = text_config.num_key_value_heads * text_config.head_dim
    vision_names = (
        (".attn.qkv_proj.", ".attn.qkv."),
        (".attn.o_proj.", ".attn.proj."),
        (".mlp.up_proj.", ".mlp.linear_fc1."),
        (".mlp.down_proj.", ".mlp.linear_fc2."),
    )
    state: dict[str, torch.Tensor] = {}
    for index, (name, parameter) in enumerate(template.named_parameters()):
        values = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
        tensor = (((values + index) % 17 + 1) / 256).to(parameter.dtype)
        if name.startswith("mm_encoder.visual."):
            name = "model.visual." + name.removeprefix("mm_encoder.visual.")
            for runtime_name, checkpoint_name in vision_names:
                name = name.replace(runtime_name, checkpoint_name)
            state[name] = tensor
            continue
        name = name.removeprefix("llm.")
        if name == "lm_head.weight":
            state[name] = tensor
            continue
        name = "model.language_model." + name.removeprefix("model.")
        prefix, _, leaf = name.rpartition(".")
        if name.endswith(".linear_attn.in_proj_qkvz.weight"):
            prefix = name.removesuffix("in_proj_qkvz.weight")
            state[prefix + "in_proj_qkv.weight"] = tensor[: 2 * key_dim + value_dim]
            state[prefix + "in_proj_z.weight"] = tensor[2 * key_dim + value_dim :]
        elif name.endswith(".linear_attn.in_proj_ba.weight"):
            prefix = name.removesuffix("in_proj_ba.weight")
            state[prefix + "in_proj_b.weight"] = tensor[:num_value_heads]
            state[prefix + "in_proj_a.weight"] = tensor[num_value_heads:]
        elif name.endswith(".linear_attn.conv1d.weight"):
            state[name] = tensor.unsqueeze(1)
        elif name.endswith(".self_attn.qkv_proj.weight"):
            prefix = name.removesuffix("qkv_proj.weight")
            state[prefix + "q_proj.weight"] = tensor[:q_rows]
            state[prefix + "k_proj.weight"] = tensor[q_rows : q_rows + kv_rows]
            state[prefix + "v_proj.weight"] = tensor[q_rows + kv_rows :]
        elif name.endswith(".mlp.experts.backend.w3_w1_weight"):
            # `w3_w1_weight` holds the up rows before the gate rows; the stack holds gate first.
            up, gate = tensor.chunk(2, dim=1)
            state[name.removesuffix("backend.w3_w1_weight") + "gate_up_proj"] = torch.cat(
                [gate, up], dim=1
            )
        elif name.endswith(".mlp.experts.backend.w2_weight"):
            state[name.removesuffix("backend.w2_weight") + "down_proj"] = tensor
        elif name.endswith(".mlp.shared_expert.gate_up_proj.weight"):
            prefix = name.removesuffix("gate_up_proj.weight")
            gate, up = tensor.chunk(2, dim=0)
            state[prefix + "gate_proj.weight"] = gate
            state[prefix + "up_proj.weight"] = up
        elif leaf == "weight" and prefix.endswith(".input_mix_weight_down_block_inject"):
            block_name = prefix.removeprefix("model.language_model.").removesuffix(
                ".input_mix_weight_down_block_inject"
            )
            block = template.llm.get_submodule(f"model.{block_name}")
            offset, count = block.input_mix_injection_offset, block.hc_count
            prefix = prefix.removesuffix("input_mix_weight_down_block_inject")
            state[prefix + "input_mix_weight_down.weight"] = tensor[:offset]
            state[prefix + "block_inject_weight.weight"] = tensor[offset : offset + count]
        elif name.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            prefix = name.removesuffix("weight")
            for shard, rows in enumerate(tensor.tensor_split(text_config.split_ngram_parts)):
                state[f"{prefix}shard_{shard}.weight"] = rows.contiguous()
        else:
            state[name] = tensor
    # The hash buffers of the PLE n-gram embedding, as the checkpoints store them.
    for name, buffer in template.llm.named_buffers():
        if ".ple.ple_embedding." in name:
            state["model.language_model." + name.removeprefix("model.")] = buffer.cpu().clone()
    return state


def _hf_checkpoint_loader(state_dict: dict[str, torch.Tensor]):
    """Return a `prepare_producer` hook that loads `state_dict` like a real HF load."""

    def _load(model: nn.Module) -> None:
        mapper = Qwen4ExpHfWeightMapper()
        mapper.init_model_and_config(model, model.model_config)
        model.load_weights(dict(state_dict), mapper)

    return _load


def _qualify(model: nn.Module):
    """Qualify `model` with the identity that `ModelLoader` captures before construction."""
    return mx_loading_mod.qualify_post_transform_profile(
        model,
        config_identity=_CONFIG_IDENTITY,
        speculative_mode=None,
        loads_draft_weights=False,
    )


def _runtime_config(model: nn.Module) -> PostTransformRuntimeConfig:
    """Realize the runtime config of a constructed root."""
    return PostTransformRuntimeConfig.from_model_config(model.model_config, model=model)


def _qwen4_exp_runtime_config(**overrides: object) -> PostTransformRuntimeConfig:
    """The realized runtime config of the qualified TP 1 envelope, with overrides."""
    values = {
        "dtype": "bfloat16",
        "quant_algorithm": "none",
        "kv_cache_quant_algorithm": "none",
        "layerwise_quantization": False,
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
        "rope_type": "mrope",
        "rope_fusion": False,
        "sliding_window": None,
        "sparse_attention_algorithm": "qsa",
        "layerwise_quant_algorithm": "none",
    }
    values.update(overrides)
    return PostTransformRuntimeConfig(**values)


def _moe_block(model: nn.Module, layer: int = 0) -> nn.Module:
    return model.llm.model.layers[layer].mlp


def _qwen4_exp_layout_state(model: nn.Module) -> dict[str, object]:
    """Structural and realized facts that the profile's layout ABI depends on."""
    layers = model.llm.model.layers
    attention = layers[_QSA_LAYER].self_attn
    ple = layers[_PLE_LAYER].ple.ple_embedding
    backend = _moe_block(model).experts.backend
    return {
        "mm_encoder_present": model.mm_encoder is not None,
        "layer_types": tuple(type(layer).__name__ for layer in layers),
        "ple_layers": tuple(index for index, layer in enumerate(layers) if layer.ple is not None),
        "rope_fusion": attention.rope_fusion,
        "sparse_algorithm": attention.sparse_params.algorithm,
        "tied_lm_head": (
            model.llm.lm_head.weight.data_ptr() == model.llm.model.embed_tokens.weight.data_ptr()
        ),
        "backend_type": type(backend).__name__,
        "w3_w1_weight_shape": tuple(backend.w3_w1_weight.shape),
        "w2_weight_shape": tuple(backend.w2_weight.shape),
        "hc_injection_offsets": tuple(
            (block.input_mix_injection_offset, block.hc_count)
            for layer in layers
            for block in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
        ),
        "ple_table_shape": tuple(ple.ngram_embedding.weight.shape),
        "ple_vocab_range": (int(ple.vocab_start_index), int(ple.vocab_end_index)),
    }


def _module_state_without_load_inputs(model: nn.Module) -> dict[str, object]:
    """`module_state_snapshot` without the expert backends' `weight_loading_mode`.

    The weight mapper sets that attribute to the layout of the tensors that it
    gives `load_weights()`, and only `load_weights()` reads it. A staged
    receiver never loads, so it keeps the construction default.
    """
    return {
        key: value
        for key, value in module_state_snapshot(model).items()
        if not key.endswith(".experts.backend.weight_loading_mode")
    }


def _hidden_states(model: nn.Module) -> torch.Tensor:
    router_weight = _moe_block(model).gate.weight
    values = torch.arange(
        4 * _HIDDEN_SIZE, dtype=torch.float32, device=router_weight.device
    ).reshape(4, _HIDDEN_SIZE)
    return ((values % 17) - 8).to(router_weight.dtype) / 17


def _router_logits(model: nn.Module) -> torch.Tensor:
    return _moe_block(model).gate(_hidden_states(model))


def _shared_expert_output(model: nn.Module) -> torch.Tensor:
    """Run the first layer's shared expert and its gate on fixed hidden states."""
    block = _moe_block(model)
    hidden_states = _hidden_states(model)
    return torch.cat(
        [block.shared_expert(hidden_states), block.shared_expert_gate(hidden_states)], dim=-1
    )


def _routed_expert_output(model: nn.Module) -> torch.Tensor:
    """Run the first layer's routed experts on fixed hidden states.

    The synthetic router logits send the four tokens to experts {0, 1}, {2, 3},
    {4, 5} and {6, 7}. So every expert, and every rank of the MoE-EP
    partitions, does work. Top-2 routing keeps the CUTLASS finalize
    deterministic. Under MoE TP or EP the result is this rank's partial sum.
    """
    hidden_states = _hidden_states(model)
    router_logits = torch.zeros(4, _NUM_EXPERTS, dtype=hidden_states.dtype)
    for token in range(4):
        router_logits[token, 2 * token] = 4.0
        router_logits[token, 2 * token + 1] = 3.0
    output = _moe_block(model).experts(
        hidden_states, router_logits.to(hidden_states.device), use_dp_padding=False
    )
    torch.cuda.synchronize()
    return output


def _lifecycle_case(
    checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_dict: dict[str, torch.Tensor],
    *,
    tp_size: int = 1,
    rank: int = 0,
    moe_ep_size: int = -1,
) -> tuple[PostTransformQualificationCase, dict[str, torch.Tensor]]:
    """Build the lifecycle case whose producer runs the real HF load of `state_dict`.

    Also returns the factory parameters that the load overwrites, for
    `assert_every_parameter_was_loaded`. The routed-expert output runs on SM90
    and newer, where the fixture's CUTLASS forward is validated.
    """

    def factory(
        model_class: type[nn.Module] = modeling_qwen4_exp_mod.Qwen4ExpForConditionalGeneration,
    ) -> nn.Module:
        return _tiny_qwen4_exp_model(
            checkpoint_dir,
            monkeypatch,
            model_class=model_class,
            tp_size=tp_size,
            rank=rank,
            moe_ep_size=moe_ep_size,
        )

    output_probes = [
        ("linear-outputs", _linear_outputs),
        ("vision-patch-embed", _vision_patch_embed_output),
        ("derived-tensor-caches", _derived_tensor_caches),
        ("router-logits", _router_logits),
        ("shared-expert", _shared_expert_output),
    ]
    if tp_size == 1:
        output_probes.append(("embedding-logits", _embedding_logits))
    if get_sm_version() >= 90:
        output_probes.append(("routed-experts", _routed_expert_output))
    prepare_producer, factory_parameters = keep_factory_parameters(
        _hf_checkpoint_loader(state_dict)
    )
    case = PostTransformQualificationCase(
        profile_id=_PROFILE_ID,
        model_factory=factory,
        unqualified_model_factory=lambda: factory(_UnqualifiedQwen4ExpRoot),
        qualify_model=_qualify,
        state_probes=(
            ("layout", _qwen4_exp_layout_state),
            ("module-state", _module_state_without_load_inputs),
        ),
        output_probes=tuple(output_probes),
        prepare_producer=prepare_producer,
    )
    return case, factory_parameters


def _checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write the tiny config, and build its checkpoint from a TP 1 template model."""
    checkpoint_dir = _write_tiny_checkpoint_config(tmp_path / "ckpt")
    state_dict = _checkpoint_state_dict(_tiny_qwen4_exp_model(checkpoint_dir, monkeypatch))
    return checkpoint_dir, state_dict


@_requires_cutlass_bf16_moe
def test_qwen4_exp_profile_qualifies_full_staged_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A staged complete-model receiver matches a producer that ran the real load path.

    The producer loads the checkpoint through the production weight mapper and
    then runs every post-load hook. The receiver only gets the producer's
    parameters and the staged finalization walks.
    """
    checkpoint_dir, state_dict = _checkpoint(tmp_path, monkeypatch)

    case, factory_parameters = _lifecycle_case(checkpoint_dir, monkeypatch, state_dict)
    producer, receiver = assert_post_transform_lifecycle_equivalent(case)

    assert_every_parameter_was_loaded(producer, factory_parameters)
    decision = _qualify(receiver)
    assert decision.transform_abi_id == QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1
    assert (
        mx_loading_mod.get_post_transform_transfer_scope(receiver)
        is PostTransformTransferScope.COMPLETE_MODEL
    )
    assert _runtime_config(producer) == _qwen4_exp_runtime_config()

    # The producer's bytes come from the checkpoint through the weight mapper.
    text = "model.language_model.layers."
    gdn = producer.llm.model.layers[0].linear_attn
    assert torch.equal(
        gdn.in_proj_qkvz.weight.cpu(),
        torch.cat(
            [state_dict[f"{text}0.linear_attn.in_proj_qkv.weight"]]
            + [state_dict[f"{text}0.linear_attn.in_proj_z.weight"]]
        ),
    )
    assert torch.equal(
        gdn.in_proj_ba.weight.cpu(),
        torch.cat(
            [
                state_dict[f"{text}0.linear_attn.in_proj_b.weight"],
                state_dict[f"{text}0.linear_attn.in_proj_a.weight"],
            ]
        ),
    )
    assert gdn.A_log.dtype == gdn.dt_bias.dtype == torch.float32
    hyper_connection = producer.llm.model.layers[0].attn_hyper_connection
    packed = hyper_connection.input_mix_weight_down_block_inject.weight.cpu()
    offset, count = hyper_connection.input_mix_injection_offset, hyper_connection.hc_count
    hc_prefix = f"{text}0.attn_hyper_connection."
    assert torch.equal(packed[:offset], state_dict[hc_prefix + "input_mix_weight_down.weight"])
    assert torch.equal(
        packed[offset : offset + count], state_dict[hc_prefix + "block_inject_weight.weight"]
    )
    assert not packed[offset + count :].any()
    ple = producer.llm.model.layers[_PLE_LAYER].ple.ple_embedding
    ple_prefix = f"{text}{_PLE_LAYER}.ple.ple_embedding.ngram_embedding.shard_"
    assert torch.equal(
        ple.ngram_embedding.weight.cpu(),
        torch.cat([state_dict[f"{ple_prefix}{shard}.weight"] for shard in range(128)]),
    )
    backend = _moe_block(producer).experts.backend
    gate_up = state_dict[f"{text}0.mlp.experts.gate_up_proj"]
    for expert in range(_NUM_EXPERTS):
        gate, up = gate_up[expert].chunk(2, dim=0)
        # `w3_w1_weight` stacks the up projection before the gate projection.
        assert torch.equal(backend.w3_w1_weight[expert].cpu(), torch.cat([up, gate]))
    assert _qwen4_exp_layout_state(producer) == {
        "mm_encoder_present": True,
        "layer_types": ("Qwen4ExpDecoderLayer",) * 4,
        "ple_layers": (_PLE_LAYER,),
        "rope_fusion": False,
        "sparse_algorithm": "qsa",
        "tied_lm_head": False,
        "backend_type": "TrtllmCutlassUnquantizedImpl",
        "w3_w1_weight_shape": (_NUM_EXPERTS, 2 * _MOE_INTERMEDIATE_SIZE, _HIDDEN_SIZE),
        "w2_weight_shape": (_NUM_EXPERTS, _HIDDEN_SIZE, _MOE_INTERMEDIATE_SIZE),
        "hc_injection_offsets": ((offset, count),) * 8,
        "ple_table_shape": tuple(ple.ngram_embedding.weight.shape),
        "ple_vocab_range": (0, ple.ngram_embedding.weight.shape[0]),
    }


@_requires_cutlass_bf16_moe
@pytest.mark.parametrize("tp_size, rank, moe_ep_size, moe_tp_size", _RANK_PARTITIONS)
def test_qwen4_exp_profile_qualifies_rank_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tp_size: int,
    rank: int,
    moe_ep_size: int,
    moe_tp_size: int,
) -> None:
    """A staged receiver matches the producer on the last rank of each admitted partition.

    The rank splits the Gated DeltaNet heads, the attention heads, the PLE table
    rows and the vision heads. The MoE partition splits the routed experts.
    """
    checkpoint_dir, state_dict = _checkpoint(tmp_path, monkeypatch)

    case, factory_parameters = _lifecycle_case(
        checkpoint_dir,
        monkeypatch,
        state_dict,
        tp_size=tp_size,
        rank=rank,
        moe_ep_size=moe_ep_size,
    )
    producer, receiver = assert_post_transform_lifecycle_equivalent(case)

    assert_every_parameter_was_loaded(producer, factory_parameters)
    assert _qualify(receiver).qualified
    realized_ep_size = moe_ep_size if moe_ep_size > 0 else 1
    assert _runtime_config(producer) == _qwen4_exp_runtime_config(
        tp_size=tp_size,
        attention_tp_size=tp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=realized_ep_size,
    )
    ple = producer.llm.model.layers[_PLE_LAYER].ple.ple_embedding
    rows = ple.ngram_embedding.weight.shape[0]
    assert (int(ple.vocab_start_index), int(ple.vocab_end_index)) == (
        rank * rows,
        (rank + 1) * rows,
    )


@_requires_cutlass_bf16_moe
def test_staged_qwen4_exp_finalization_preserves_mx_tensor_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Routed-expert, PLE, hyper-connection and vision tensors stay in the MX catalog.

    MX registers tensors after the receiver's alias preparation and publishes
    them after finalization. So the catalog must not change in between, and it
    must match the producer's names, shapes and dtypes.
    """
    checkpoint_dir, state_dict = _checkpoint(tmp_path, monkeypatch)
    producer = _tiny_qwen4_exp_model(checkpoint_dir, monkeypatch)
    _hf_checkpoint_loader(state_dict)(producer)
    model_hooks_mod.walk_full_post_load(producer)
    receiver = _tiny_qwen4_exp_model(checkpoint_dir, monkeypatch)

    model_hooks_mod.prepare_post_transform_receiver(receiver)
    registered_catalog = mx_canonical_parameter_catalog(receiver)
    model_hooks_mod.setup_aliases(receiver)
    model_hooks_mod.mark_weights_transformed(receiver)
    model_hooks_mod.walk_cache_state(receiver)
    published_catalog = mx_canonical_parameter_catalog(receiver)

    assert published_catalog == registered_catalog
    assert any(name.startswith("mm_encoder.") for name in registered_catalog)
    prefix = "llm.model.layers."
    assert {
        f"{prefix}0.mlp.experts.backend.w3_w1_weight",
        f"{prefix}0.mlp.experts.backend.w2_weight",
        f"{prefix}0.attn_hyper_connection.input_mix_weight_down_block_inject.weight",
        f"{prefix}0.linear_attn.in_proj_qkvz.weight",
        f"{prefix}{_PLE_LAYER}.ple.ple_embedding.ngram_embedding.weight",
        f"{prefix}{_QSA_LAYER}.self_attn.indexer.index_qk_proj.weight",
        "llm.model.hyper_connection_mixer.input_mix_weight_down.weight",
    } <= registered_catalog.keys()
    # The PLE hash buffers come from the config on both sides; MX does not transfer them.
    assert not any("ngram_heads_offsets" in name for name in registered_catalog)
    producer_layout = {
        name: entry[1:] for name, entry in mx_canonical_parameter_catalog(producer).items()
    }
    assert {name: entry[1:] for name, entry in registered_catalog.items()} == producer_layout
    producer_ple = producer.llm.model.layers[_PLE_LAYER].ple.ple_embedding
    receiver_ple = receiver.llm.model.layers[_PLE_LAYER].ple.ple_embedding
    for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        assert torch.equal(getattr(producer_ple, name), getattr(receiver_ple, name)), name


@_requires_cutlass_bf16_moe
@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_moe"])
def test_qwen4_exp_qualification_requires_preconstruction_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_type: str
) -> None:
    """Both checkpoint model types capture the registered identity before construction.

    The constructed root reports the inner text identity, which never
    qualifies. `ModelLoader` therefore qualifies with the identity that it
    captured before construction.
    """
    checkpoint_dir = _write_tiny_checkpoint_config(tmp_path / "ckpt", model_type)
    preconstruction_identity = PostTransformConfigIdentity.from_model_config(
        SimpleNamespace(pretrained_config=load_pretrained_config(str(checkpoint_dir)))
    )
    model = _tiny_qwen4_exp_model(checkpoint_dir, monkeypatch)

    post_construction_identity = PostTransformConfigIdentity.from_model_config(model.model_config)
    decision = mx_loading_mod.qualify_post_transform_profile(
        model,
        config_identity=post_construction_identity,
        speculative_mode=None,
        loads_draft_weights=False,
    )

    assert preconstruction_identity == _CONFIG_IDENTITY
    assert post_construction_identity != _CONFIG_IDENTITY
    assert not decision.qualified
    assert _qualify(model).qualified


@_requires_cutlass_bf16_moe
def test_qwen4_exp_without_local_encoder_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without its local encoder the root carries only the language model and falls back."""
    model = _tiny_qwen4_exp_model(
        _write_tiny_checkpoint_config(tmp_path / "ckpt"), monkeypatch, disable_mm_encoder=True
    )

    assert model.mm_encoder is None
    assert (
        mx_loading_mod.get_post_transform_transfer_scope(model)
        is PostTransformTransferScope.LANGUAGE_MODEL
    )
    assert _qualify(model).reason is PostTransformQualificationReason.TRANSFER_SCOPE_NOT_REGISTERED


@_requires_cutlass_bf16_moe
def test_mx_load_of_a_qwen4_exp_root_with_host_resident_ple_table_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PLE host offload keeps the n-gram table in pinned host memory, which MX cannot fill."""
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD", "1")
    model = _tiny_qwen4_exp_model(_write_tiny_checkpoint_config(tmp_path / "ckpt"), monkeypatch)
    mx_checkpoint_loader = SimpleNamespace(checkpoint_format=CheckpointFormat.MX)

    with pytest.raises(UnsupportedError, match="Host-resident model weights"):
        model_loader_mod._check_post_init_model_compat(
            model, LoadFormat.AUTO, mx_checkpoint_loader, CheckpointIOPolicy.AUTO
        )


def _qualify_registry(**overrides: object):
    """Qualify the registered Qwen4Exp identity directly, with `overrides` applied."""
    arguments = {
        "root_model_class": modeling_qwen4_exp_mod.Qwen4ExpForConditionalGeneration,
        "architecture": "Qwen4ExpForConditionalGeneration",
        "model_type": "qwen4_exp",
        "speculative_mode": None,
        "protocol_version": mx_loading_mod.MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
        "transfer_scope": PostTransformTransferScope.COMPLETE_MODEL,
        "runtime_config": _qwen4_exp_runtime_config(),
    }
    arguments.update(overrides)
    return mx_loading_mod.MX_POST_TRANSFORM_PROFILE_REGISTRY.qualify(**arguments)


@pytest.mark.cpu_only
def test_qwen4_exp_profile_matches_its_exact_identity() -> None:
    """The registered identity qualifies with its own ABI, which no other profile shares."""
    decision = _qualify_registry()

    assert decision.qualified
    assert decision.profile.profile_id == _PROFILE_ID
    assert decision.transform_abi_id == QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1
    assert decision.transform_abi_id != QWEN3_5_MOE_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "runtime_overrides",
    [
        {},
        {"tp_size": 2, "moe_tp_size": 2, "attention_tp_size": 2},
        {"tp_size": 2, "moe_tp_size": 1, "moe_ep_size": 2, "attention_tp_size": 2},
        {"tp_size": 4, "moe_tp_size": 4, "attention_tp_size": 4},
        {"tp_size": 4, "moe_tp_size": 2, "moe_ep_size": 2, "attention_tp_size": 4},
        {"tp_size": 4, "moe_tp_size": 1, "moe_ep_size": 4, "attention_tp_size": 4},
    ],
    ids=["tp1", "moe-tp2", "moe-ep2", "tp4-moe-tp4", "tp4-moe-tp2-ep2", "tp4-moe-ep4"],
)
@pytest.mark.parametrize("sm_version", [None, 90, 100, 103])
def test_qwen4_exp_profile_qualifies_admitted_partitions_on_any_sm(
    runtime_overrides: dict[str, object], sm_version: int | None
) -> None:
    """Every admitted partition up to TP 4 qualifies, and no SM version blocks the BF16 profile."""
    decision = _qualify_registry(
        runtime_config=_qwen4_exp_runtime_config(sm_version=sm_version, **runtime_overrides)
    )

    assert decision.qualified


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        pytest.param(
            {"root_model_class": modeling_qwen4_exp_mod.Qwen4ExpForCausalLM},
            PostTransformQualificationReason.ROOT_MODEL_CLASS_NOT_REGISTERED,
            id="text-only-root",
        ),
        pytest.param(
            {"root_model_class": _UnqualifiedQwen4ExpRoot},
            PostTransformQualificationReason.ROOT_MODEL_CLASS_NOT_REGISTERED,
            id="subclass-root",
        ),
        pytest.param(
            {"architecture": "Qwen4MoeForConditionalGeneration"},
            PostTransformQualificationReason.ARCHITECTURE_NOT_REGISTERED,
            id="checkpoint-architecture-of-qwen4-35b",
        ),
        pytest.param(
            {"model_type": "qwen4_moe"},
            PostTransformQualificationReason.MODEL_TYPE_NOT_REGISTERED,
            id="checkpoint-model-type-of-qwen4-35b",
        ),
        pytest.param(
            {"transfer_scope": PostTransformTransferScope.LANGUAGE_MODEL},
            PostTransformQualificationReason.TRANSFER_SCOPE_NOT_REGISTERED,
            id="language-model-scope",
        ),
        pytest.param(
            {"speculative_mode": "mtp"},
            PostTransformQualificationReason.SPECULATIVE_MODE_NOT_REGISTERED,
            id="mtp",
        ),
    ],
)
def test_qwen4_exp_profile_rejects_other_identities(
    overrides: dict[str, object], reason: PostTransformQualificationReason
) -> None:
    assert _qualify_registry(**overrides).reason is reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("runtime_overrides", "dimension"),
    [
        pytest.param({"sparse_attention_enabled": False}, "sparse_attention_enabled", id="dense"),
        pytest.param({"sparse_attention_algorithm": "dsa"}, "sparse_attention_algorithm", id="dsa"),
        pytest.param({"rope_type": "default"}, "rope_type", id="default-rope"),
        pytest.param({"rope_fusion": True}, "rope_fusion", id="fused-rope"),
        pytest.param({"tp_size": 8, "attention_tp_size": 8, "moe_tp_size": 8}, "tp_size", id="tp8"),
        pytest.param({"attention_dp": True}, "attention_dp", id="attention-dp"),
        pytest.param({"quant_algorithm": "FP8"}, "quant_algorithm", id="fp8-weights"),
        pytest.param({"kv_cache_quant_algorithm": "FP8"}, "kv_cache_quant_algorithm", id="fp8-kv"),
        pytest.param({"moe_backend": "TRTLLM"}, "moe_backend", id="trtllm-moe"),
        pytest.param({"tied_word_embeddings": True}, "tied_word_embeddings", id="tied"),
        pytest.param({"pp_size": 2}, "pp_size", id="pp2"),
        pytest.param({"multi_node": True}, "multi_node", id="spanning-instance"),
    ],
)
def test_qwen4_exp_profile_rejects_unqualified_runtime_variants(
    runtime_overrides: dict[str, object], dimension: str
) -> None:
    decision = _qualify_registry(runtime_config=_qwen4_exp_runtime_config(**runtime_overrides))

    assert decision.reason is PostTransformQualificationReason.RUNTIME_CONFIG_NOT_SUPPORTED
    assert dimension in decision.unsupported_runtime_dimensions
