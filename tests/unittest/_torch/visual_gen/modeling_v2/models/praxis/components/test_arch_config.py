# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading the Praxis-1 architecture from a checkpoint config, and refusing other variants."""

import copy
import dataclasses
from pathlib import Path

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig

pytestmark = pytest.mark.cpu_only

# The architecture sections of the native config.json of the published YAM checkpoint
# (runwayml/praxis-1-yam, "format_version": 2), verbatim.
YAM_MODEL_CONFIG = {
    "format_version": 2,
    "model_type": "praxis",
    "embodiment": "bimanual",
    "torch_dtype": "bfloat16",
    "fp32_tensors": ["*.ffn.expert_bias"],
    "backbone": {
        "dim": 3072,
        "timestep_dim": 128,
        "num_registers": 4,
        "modulation_dtype": "mixed",
        "norm_eps": 1e-06,
        "norm_compute_dtype": "float32",
        "attention": {
            "num_heads": 24,
            "num_kv_heads": 8,
            "head_dim": 128,
            "gated": True,
            "qk_norm_eps": 1e-06,
            "qk_norm_compute_dtype": "float32",
            "rope_after_norm": False,
            "flex_block_size": 128,
            "backend": "flash",
        },
        "rope": {
            "base": 26000000,
            "dim": 128,
            "effective_dim": 64,
            "max_seq_len": 90000000,
            "efficient_cache_max": 1000000,
            "max_intra": 360,
            "max_inter": 129600,
            "chunked_video_layout": True,
            "n_chunks": None,
            "time_scale": 1.0,
            "n_tiles": None,
            "ref_placement": "group",
        },
        "moe": {
            "num_experts": 129,
            "num_routed_experts": 128,
            "shared_expert": True,
            "top_k": 9,
            "top_k_routed": 8,
            "expert_hidden": 1280,
            "router_activation": "sigmoid",
            "router_dtype": "float32",
            "routed_scaling_factor": 2.5,
            "no_expert_slots": False,
            "routed_weight_layout": "expert_first",
            "dispatch_chunk_size": 16384,
        },
        "dense_ffn_hidden": 11520,
        "encoder": {
            "depth": 14,
            "dense_blocks": [0, 1],
            "tap_blocks": [0, 2, 4, 6, 7, 9, 11, 13],
            "input_projections": {
                "TextEncodingTensor": {"c_in": 2048, "timestep_modulated": False},
                "VideoTensor": {"c_in": 192, "move_dim": True, "timestep_modulated": True},
            },
            "output_projections": {"VideoTensor": {"c_out": 3072, "move_dim": True}},
            "positive_zero_residual_add": True,
        },
        "decoder": {
            "depth": 6,
            "dense_blocks": [0],
            "modulation_dim": 3072,
            "unpatch_factor": [1, 2, 2],
            "input_projections": {
                "VideoTensor": {"c_in": 48, "move_dim": True, "timestep_modulated": True}
            },
            "output_projections": {"VideoTensor": {"c_out": 48, "move_dim": True}},
            "positive_zero_residual_add": True,
        },
        "layout": "chunk_causal",
    },
    "action_expert": {
        "dim": 1024,
        "num_layers": 16,
        "num_heads": 16,
        "head_dim": 64,
        "trunk_dim": 3072,
        "action_patch_dim": 80,
        "proprio_patch_dim": 20,
        "num_future_per_chunk": 8,
        "max_chunks": 16,
        "max_action_tokens": 64,
        "tap_norm": True,
        "clean_only_conditioning": False,
        "rope_cross": False,
        "rope_self": False,
        "rope_base": 100.0,
        "absolute_positions": True,
        "action_pos_table": False,
        "future_chunk_offset": "zero",
        "rope": {
            "kind": "trunk",
            "dim": 64,
            "effective_dim": 64,
            "base": 26000000,
            "table_size": 1000000,
            "order": "before_norm",
        },
        "global_order": ["register", "anchor", "text"],
        "attention": "flex_dynamic",
        "flex_kernel_options": {
            "fwd_BLOCK_M": 32,
            "fwd_BLOCK_N": 128,
            "num_warps": 4,
            "num_stages": 3,
        },
        "head_plus_zero": True,
        "layout_stamp": 20260924,
    },
}
# The YAM architecture: the published backbone with the two-arm action and proprio patches.
YAM_ARCH = dataclasses.replace(PraxisArchConfig(), action_dim=80, proprio_dim=20)


def _yam_checkpoint_dir() -> Path:
    """The staged YAM checkpoint; fails when it is missing (tests/unittest/_torch/visual_gen/AGENTS.md)."""
    from utils.llm_data import get_checkpoint

    return Path(get_checkpoint("praxis-1/praxis-1-yam"))


def test_defaults_are_the_published_architecture():
    arch = PraxisArchConfig()
    assert (arch.dim, arch.num_heads, arch.num_kv_heads, arch.head_dim) == (3072, 24, 8, 128)
    assert (arch.encoder_depth, arch.encoder_dense_blocks) == (14, (0, 1))
    assert arch.tap_blocks == (0, 2, 4, 6, 7, 9, 11, 13)
    assert (arch.decoder_depth, arch.decoder_dense_blocks, arch.patch_area) == (6, (0,), 4)
    assert (arch.num_routed_experts, arch.top_k, arch.expert_hidden) == (128, 8, 1280)
    assert (arch.expert_dim, arch.expert_layers, arch.expert_heads) == (1024, 16, 16)
    assert (arch.action_dim, arch.proprio_dim) == (40, 10)  # single-arm (DROID)


def test_reads_the_published_yam_config():
    assert PraxisArchConfig.from_model_config(YAM_MODEL_CONFIG) == YAM_ARCH


def test_reads_the_yam_checkpoint_config_on_disk():
    model_config = read_praxis_config(_yam_checkpoint_dir())["model_config"]
    assert PraxisArchConfig.from_model_config(model_config) == YAM_ARCH


def _with(path: str, value):
    config = copy.deepcopy(YAM_MODEL_CONFIG)
    *parents, key = path.split(".")
    node = config
    for parent in parents:
        node = node[parent]
    if value is KeyError:
        del node[key]
    else:
        node[key] = value
    return config


@pytest.mark.parametrize(
    "path, value",
    [
        ("backbone.layout", "causal"),
        ("backbone.modulation_dtype", KeyError),
        ("backbone.attention.rope_after_norm", True),
        ("backbone.attention.backend", "sdpa"),
        ("backbone.moe.router_activation", "softmax"),
        ("action_expert.rope.order", "after_norm"),
        ("action_expert.global_order", ["anchor", "register", "text"]),
        ("fp32_tensors", ["*.ffn.expert_bias", "*.s"]),
        ("backbone.attention.qk_norm_eps", 1e-5),
        ("backbone.rope.max_intra", 512),
        ("backbone.moe.num_experts", 128),
        ("backbone.moe.routed_weight_layout", "hidden_first"),
        ("backbone.decoder.unpatch_factor", [2, 2, 2]),
        ("action_expert.tap_norm", False),
        ("action_expert.future_chunk_offset", "serve"),
        ("action_expert.future_chunk_offset", KeyError),
    ],
)
def test_refuses_variants_it_does_not_implement(path, value):
    with pytest.raises(ValueError, match="unsupported Praxis-1 variant"):
        PraxisArchConfig.from_model_config(_with(path, value))


@pytest.mark.parametrize(
    "path",
    ["backbone.moe.num_experts", "fp32_tensors", "backbone.rope.dim", "action_expert.tap_norm"],
)
def test_optional_keys_may_be_missing(path):
    assert PraxisArchConfig.from_model_config(_with(path, KeyError)) == YAM_ARCH


@pytest.mark.parametrize(
    "overrides",
    [
        dict(encoder_dense_blocks=(0, 2)),
        dict(tap_blocks=(0, 2, 4)),
        dict(tap_blocks=(0, 2, 4, 6, 7, 9, 11, 14)),
        dict(latent_channels=96),
        dict(num_kv_heads=7),
        dict(top_k=129),
        dict(expert_rope_dim=32),
        dict(attention_backend="sdpa"),
    ],
)
def test_rejects_inconsistent_architectures(overrides):
    with pytest.raises(ValueError, match="invalid Praxis-1 architecture"):
        dataclasses.replace(PraxisArchConfig(), **overrides)
