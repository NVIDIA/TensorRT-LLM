# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The full-size Praxis-1 state dict, built on the meta device, against the checkpoint layout.

The expected keys and shapes below restate the module tree of sglang's port (sgl-project/sglang PR
49872), whose parameter names are the checkpoint keys, for the published configs. With
``LLM_MODELS_ROOT`` holding ``praxis-1/praxis-1-yam``, the real index and shard headers are checked
too (headers only; no tensor data is read).
"""

import dataclasses
import json
import struct
from collections import Counter
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import (
    PraxisTransformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig

pytestmark = pytest.mark.cpu_only

DROID = PraxisArchConfig()
YAM = dataclasses.replace(DROID, action_dim=80, proprio_dim=20)
# total_size of model.safetensors.index.json of the published YAM checkpoint.
YAM_CHECKPOINT_BYTES = 54_404_931_368
# Keys per component of either checkpoint.
KEY_COUNTS = {"backbone.encoder": 246, "backbone.decoder": 121, "action_expert": 200}


def _block(prefix: str, cfg: PraxisArchConfig, *, dense: bool) -> dict[str, tuple[int, ...]]:
    c, d = cfg.dim, cfg.head_dim
    hq, hkv = c // d, cfg.num_kv_heads
    keys = {
        "s": (),
        "ln_in.weight": (c,),
        "ln_out.weight": (c,),
        "mha.in_proj.q_weight": (hq * d, c),
        "mha.in_proj.k_weight": (hkv * d, c),
        "mha.in_proj.v_weight": (hkv * d, c),
        "mha.gate_proj.weight": (hq, c),
        "mha.q_norm.weight": (d,),
        "mha.k_norm.weight": (d,),
        "mha.out_proj.weight": (c, hq * d),
        "mha.out_proj.bias": (c,),
    }
    if dense:
        f = cfg.dense_ffn_hidden
        keys |= {
            "ffn.0.linear.a_weight": (f, c),
            "ffn.0.linear.b_weight": (f, c),
            "ffn.1.weight": (c, f),
        }
    else:
        e, h = cfg.num_routed_experts, cfg.expert_hidden
        keys |= {
            "ffn.expert_bias": (e,),
            "ffn.router.weight": (e, c),
            "ffn.routed.gate_up_weight": (e, c, 2 * h),
            "ffn.routed.down_weight": (e, h, c),
            "ffn.shared.gate_up": (c, 2 * h),
            "ffn.shared.down": (h, c),
        }
    return {f"{prefix}.{key}": shape for key, shape in keys.items()}


def _tower(prefix: str, cfg: PraxisArchConfig, *, encoder: bool) -> dict[str, tuple[int, ...]]:
    c, td = cfg.dim, cfg.timestep_dim
    keys = {
        f"{prefix}.registers": (1, cfg.num_registers, c),
        f"{prefix}.t_embedding.freqs": (1, td),
        f"{prefix}.t_embedding.phases": (1, td),
        f"{prefix}.t_proj.VideoTensor.weight": (2 * c, td),
        f"{prefix}.t_proj.VideoTensor.bias": (2 * c,),
    }
    if encoder:
        text = f"{prefix}.input_projections.TextEncodingTensor.proj"
        keys |= {
            f"{text}.0.weight": (4 * c, cfg.text_dim),
            f"{text}.0.bias": (4 * c,),
            f"{text}.2.weight": (c, 4 * c),
            f"{text}.2.bias": (c,),
            f"{text}.3.weight": (c,),
            f"{prefix}.input_projections.VideoTensor.proj.weight": (c, cfg.latent_channels),
            f"{prefix}.input_projections.VideoTensor.proj.bias": (c,),
            f"{prefix}.output_projections.VideoTensor.proj.weight": (c, c),
            f"{prefix}.output_projections.VideoTensor.proj.bias": (c,),
        }
        depth, num_dense = cfg.encoder_depth, len(cfg.encoder_dense_blocks)
    else:
        out = f"{prefix}.output_projections.VideoTensor.proj"
        keys |= {
            f"{prefix}.input_projections.VideoTensor.proj.weight": (c, cfg.decoder_channels),
            f"{prefix}.input_projections.VideoTensor.proj.bias": (c,),
            f"{out}.0.weight": (c,),
            f"{out}.1.weight": (cfg.decoder_channels, c),
            f"{out}.1.bias": (cfg.decoder_channels,),
        }
        depth, num_dense = cfg.decoder_depth, len(cfg.decoder_dense_blocks)
        for i in range(depth):
            keys |= {
                f"{prefix}.core.modulators.{i}.weight": (2 * c, c),
                f"{prefix}.core.modulators.{i}.bias": (2 * c,),
            }
    for i in range(depth):
        keys |= _block(f"{prefix}.core.blocks.{i}", cfg, dense=i < num_dense)
    return keys


def _action_expert(cfg: PraxisArchConfig) -> dict[str, tuple[int, ...]]:
    d, trunk, inner = cfg.expert_dim, cfg.expert_trunk_dim, cfg.expert_heads * cfg.expert_head_dim
    keys = {
        "action_encoder.w1.weight": (d, cfg.action_dim),
        "action_encoder.w1.bias": (d,),
        "action_encoder.tau.mlp.0.weight": (d, 256),
        "action_encoder.tau.mlp.0.bias": (d,),
        "action_encoder.tau.mlp.2.weight": (d, d),
        "action_encoder.tau.mlp.2.bias": (d,),
        "action_encoder.w2.weight": (d, 2 * d),
        "action_encoder.w2.bias": (d,),
        "action_encoder.w3.weight": (d, d),
        "action_encoder.w3.bias": (d,),
        "timestep_embedder.mlp.0.weight": (d, 256),
        "timestep_embedder.mlp.0.bias": (d,),
        "timestep_embedder.mlp.2.weight": (d, d),
        "timestep_embedder.mlp.2.bias": (d,),
        "future_tokens": (cfg.num_future_per_chunk, d),
        "future_chunk_embed.weight": (cfg.max_chunks, d),
        "proprio_token": (1, d),
        "embed_proprio.weight": (d, cfg.proprio_dim),
        "embed_proprio.bias": (d,),
        "tap_proj.weight": (d, trunk),
        "text_proj.weight": (d, trunk),
        "tap_norm_scale": (trunk,),
        "head.weight": (cfg.action_dim, d),
        "head.bias": (cfg.action_dim,),
    }
    for i in range(cfg.expert_layers):
        keys |= {
            f"blocks.{i}.adaln_attn.proj.weight": (d, d),
            f"blocks.{i}.adaln_attn.proj.bias": (d,),
            f"blocks.{i}.to_q.weight": (inner, d),
            f"blocks.{i}.to_kv.weight": (2 * inner, d),
            f"blocks.{i}.to_out.weight": (d, inner),
            f"blocks.{i}.adaln_mlp.proj.weight": (d, d),
            f"blocks.{i}.adaln_mlp.proj.bias": (d,),
            f"blocks.{i}.mlp_in.weight": (8 * d, d),
            f"blocks.{i}.mlp_in.bias": (8 * d,),
            f"blocks.{i}.mlp_out.weight": (d, 4 * d),
            f"blocks.{i}.mlp_out.bias": (d,),
        }
    return {f"action_expert.{key}": shape for key, shape in keys.items()}


def expected_checkpoint_shapes(cfg: PraxisArchConfig) -> dict[str, tuple[int, ...]]:
    """Checkpoint key -> shape of the published layout for ``cfg``."""
    return (
        _tower("backbone.encoder", cfg, encoder=True)
        | _tower("backbone.decoder", cfg, encoder=False)
        | _action_expert(cfg)
    )


def _meta_state_dict(cfg: PraxisArchConfig) -> dict[str, torch.Tensor]:
    with torch.device("meta"):
        model = PraxisTransformer(cfg)
    return model.to(torch.bfloat16).state_dict()


def _component(key: str) -> str:
    return "action_expert" if key.startswith("action_expert.") else ".".join(key.split(".")[:2])


@pytest.mark.parametrize("cfg", [DROID, YAM], ids=["droid", "yam"])
def test_full_size_state_dict_is_the_checkpoint_layout(cfg):
    state = _meta_state_dict(cfg)
    expected = expected_checkpoint_shapes(cfg)
    assert set(state) == set(expected)
    assert {key: tuple(t.shape) for key, t in state.items()} == expected
    fp32 = {key for key, t in state.items() if t.dtype == torch.float32}
    assert fp32 == {key for key in state if key.endswith(".ffn.expert_bias")} and len(fp32) == 17
    assert all(t.dtype == torch.bfloat16 for key, t in state.items() if key not in fp32)
    assert Counter(_component(key) for key in state) == KEY_COUNTS


def test_yam_state_dict_has_the_size_of_the_published_checkpoint():
    state = _meta_state_dict(YAM)
    nbytes = sum(t.numel() * t.element_size() for t in state.values())
    assert nbytes == YAM_CHECKPOINT_BYTES


def _yam_checkpoint_dir() -> Path:
    """The staged YAM checkpoint; fails when it is missing (tests/unittest/_torch/visual_gen/AGENTS.md)."""
    from utils.llm_data import get_checkpoint

    return Path(get_checkpoint("praxis-1/praxis-1-yam"))


def _safetensors_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def test_yam_checkpoint_on_disk_matches_the_state_dict():
    checkpoint = _yam_checkpoint_dir()
    model_config = read_praxis_config(checkpoint)["model_config"]
    state = _meta_state_dict(PraxisArchConfig.from_model_config(model_config))
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(state)
    assert index["metadata"]["total_size"] == YAM_CHECKPOINT_BYTES
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32}
    for shard in sorted(set(index["weight_map"].values())):
        header = _safetensors_header(checkpoint / shard)
        # Each shard holds exactly the tensors the index assigns to it.
        assigned = {key for key, name in index["weight_map"].items() if name == shard}
        assert set(header) == assigned, shard
        for key, info in header.items():
            assert tuple(info["shape"]) == tuple(state[key].shape), key
            assert dtypes[info["dtype"]] == state[key].dtype, key
