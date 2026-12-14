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
"""Cosmos3 multiview (camera-rig) checkpoint tests.

Unit tests cover pipeline dispatch, the multiview config recipe (transformer ``multiview``
block and the root ``config.json`` attention policy) and strict weight loading on a reduced
config. Checkpoint-gated tests parse the real configs and check that every tensor of the real
transformer index is consumed or allow-listed, on a ``meta``-device transformer.
"""

import copy
import json
import os
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from cosmos3_multiview_test_weights import (
    COSMOS3_TRANSFER_AUTO_WEIGHT_STATS,
    checkpoint_like_multiview_weights,
    checkpoint_like_weights,
    multiview_checkpoint_shapes,
)
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.checkpoints.weight_loader import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.kernels.fused_qk_norm import (
    cosmos3_qk_rms_norm,
    cosmos3_qk_rms_norm_supported,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import (
    load_multiview_attention_policy,
    parse_multiview_attention_policy,
    parse_multiview_rig_config,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniMoTPipeline
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3MultiviewPipeline,
    _root_vlm_use_system_prompt,
    validate_safetensors_shard_layout,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    COSMOS3_EDGE_BACKBONE_TYPE,
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS,
    MULTIVIEW_RECIPE,
    NEMOTRON_DENSE_RECIPE,
    QWEN3_RECIPE,
    Cosmos3CrossAttention,
    Cosmos3FusedQKRMSNorm,
    Cosmos3VFMTransformer,
    NemotronRMSNorm,
    Qwen3VLTextRMSNorm,
    resolve_arch_recipe,
    validate_multiview_parallelism,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import (
    PIPELINE_REGISTRY,
    AutoPipeline,
    PipelineComponent,
)
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantDispatcher,
    TransformerQuantSchedule,
)

pytestmark = [pytest.mark.cosmos3, pytest.mark.usefixtures("disable_cosmos3_guardrails")]

TRANSFER_AUTO_CHECKPOINT = "Cosmos3-Nano-Transfer-Auto"


def _require_transfer_auto_checkpoint() -> str:
    return get_checkpoint(TRANSFER_AUTO_CHECKPOINT)


# ---------------------------------------------------------------------------
# Synthetic configs
# ---------------------------------------------------------------------------

# Same structure as the released checkpoint's blocks, reduced to three cameras.
_CAMERA_IDS = {
    "camera_front_wide_120fov": 0,
    "camera_cross_right_120fov": 1,
    "camera_cross_left_120fov": 5,
}


def _multiview_block() -> dict:
    return {
        "cameras": list(_CAMERA_IDS),
        "cross_view_past_window_seconds": 0.4,
        "lidar": {"latent_channels": 128},
        "rig_view_embedding": {
            "camera_ids": dict(_CAMERA_IDS),
            "lidar_id": 11,
            "num_embeddings": 12,
        },
    }


def _root_config() -> dict:
    return {
        "per_view_captions": True,
        "per_view_caption_task": "av_joint_camera_lidar_transfer",
        "model": {
            "config": {
                "joint_attn_implementation": "multiview",
                "diffusion_expert_config": {"num_view_embeddings": 12},
                "multiview_attention": {
                    "backend": "maskless",
                    "geometry_position_encoding": "baseline",
                    "maskless_cross_view_band_keys": "other_views",
                    "maskless_cross_view_band_radius": 0,
                    "maskless_cross_view_include_frame_zero": False,
                    "mask": {
                        "attention_scope": "decomposed",
                        "control_attends_sensor": True,
                        "lidar_attends_captions": True,
                        "radar_attends_captions": True,
                        "cross_view_temporal_window": {
                            "bounds": [-0.4, 0.0],
                            "includes_first_frame": False,
                        },
                        "same_view_temporal_window": {
                            "control_to_control_bounds": None,
                            "control_to_sensor_bounds": None,
                            "sensor_to_control_bounds": None,
                            "sensor_to_sensor_bounds": None,
                        },
                    },
                },
                "vlm_config": {"use_system_prompt": False},
            }
        },
    }


def _reduced_multiview_config(**overrides) -> SimpleNamespace:
    cfg = SimpleNamespace(
        action_dim=32,
        action_gen=False,
        attention_bias=False,
        attention_dropout=0.0,
        backbone_type=COSMOS3_MULTIVIEW_BACKBONE_TYPE,
        base_fps=30,
        enable_fps_modulation=True,
        head_dim=8,
        hidden_act="silu",
        hidden_size=32,
        intermediate_size=64,
        latent_channel=48,
        latent_patch_size=2,
        multiview=_multiview_block(),
        num_attention_heads=4,
        num_embodiment_domains=32,
        num_hidden_layers=2,
        num_key_value_heads=2,
        patch_latent_dim=192,
        qk_norm_for_text=True,
        rms_norm_eps=1e-6,
        rope_axes_dim=[2, 1, 1],
        rope_scaling={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "rope_type": "default",
        },
        rope_theta=5000000,
        sound_dim=None,
        sound_gen=False,
        sound_latent_fps=25,
        timestep_scale=0.001,
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        use_und_k_norm_for_gen=False,
        vocab_size=64,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _model_config(cfg: SimpleNamespace) -> DiffusionModelConfig:
    model_config = DiffusionModelConfig(pretrained_config=cfg)
    model_config.attention.backend = "VANILLA"
    return model_config


def _multiview_state_dict(cfg: SimpleNamespace) -> dict:
    """A complete synthetic multiview checkpoint (diffusers key layout of the release) with
    checkpoint-like random weights."""
    return checkpoint_like_multiview_weights(cfg)


def _key_family(key: str) -> str:
    return re.sub(r"^layers\.\d+\.", "layers.N.", key)


@pytest.mark.cpu_only
class TestCheckpointLikeWeights:
    def test_every_synthetic_key_family_has_checkpoint_statistics(self):
        shapes = multiview_checkpoint_shapes(_reduced_multiview_config())
        families = {_key_family(key).replace("layers.N.", "layers.*.") for key in shapes}
        assert families == set(COSMOS3_TRANSFER_AUTO_WEIGHT_STATS)

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError, match="some_new_head.weight"):
            checkpoint_like_weights({"some_new_head.weight": (4, 4)})
        with pytest.raises(ValueError, match="neither 1-D nor 2-D"):
            checkpoint_like_weights({"proj_in.weight": (4, 4, 4)})

    def test_rank_differing_from_the_checkpoint_raises(self):
        with pytest.raises(ValueError, match="is 1-D in the checkpoint"):
            checkpoint_like_weights({"proj_in.bias": (4, 4)})
        with pytest.raises(ValueError, match="is 2-D in the checkpoint"):
            checkpoint_like_weights({"proj_in.weight": (4,)})

    def test_draws_are_deterministic_per_seed(self):
        cfg = _reduced_multiview_config()
        first = checkpoint_like_multiview_weights(cfg)
        again = checkpoint_like_multiview_weights(cfg)
        assert list(first) == list(again)
        assert all(torch.equal(first[key], again[key]) for key in first)
        other = checkpoint_like_multiview_weights(cfg, seed=1)
        assert not torch.equal(first["proj_in.weight"], other["proj_in.weight"])

    @pytest.mark.parametrize(
        "key,shape,std",
        [
            # 1-D: the checkpoint's mean and std.
            ("layers.0.input_layernorm.weight", (65536,), 0.3339),
            # Embedding rows: the checkpoint std at any width.
            ("rig_view_embed.weight", (256, 256), 0.005223),
            # Linear at the checkpoint's input width (192): the checkpoint std.
            ("proj_in.weight", (256, 192), 0.0173),
            # Reduced linear: the checkpoint std * sqrt(4096 / 64).
            ("layers.3.self_attn.to_q.weight", (1024, 64), 0.02459 * 8.0),
        ],
    )
    def test_mean_and_std_follow_the_checkpoint(self, key, shape, std):
        group = re.sub(r"^layers\.\d+\.", "layers.*.", key)
        mean = COSMOS3_TRANSFER_AUTO_WEIGHT_STATS[group][0]
        tensor = checkpoint_like_weights({key: shape})[key]
        assert tuple(tensor.shape) == shape and tensor.dtype == torch.float32
        assert abs(tensor.std().item() / std - 1.0) < 0.02
        assert abs(tensor.mean().item() - mean) < 0.03 * std


_DROP = object()
_RIG_FRONT_WIDE = ("rig_view_embedding", "camera_ids", "camera_front_wide_120fov")


def _mutate(config: dict, path: tuple, value) -> None:
    """Set (or, for ``_DROP``, delete) a nested field of a config dict."""
    *parents, leaf = path
    node = config
    for name in parents:
        node = node[name]
    if value is _DROP:
        del node[leaf]
    else:
        node[leaf] = value


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestDispatch:
    @staticmethod
    def _detect(tmp_path, class_name: str) -> str:
        (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": class_name}))
        return AutoPipeline._detect_from_checkpoint(str(tmp_path))

    def test_multiview_class_name_resolves_to_multiview_pipeline(self, tmp_path):
        assert self._detect(tmp_path, "Cosmos3MultiviewPipeline") == "Cosmos3MultiviewPipeline"
        entry = PIPELINE_REGISTRY["Cosmos3MultiviewPipeline"]
        assert entry.pipeline_cls is Cosmos3MultiviewPipeline
        assert entry.hf_ids == ["nvidia/Cosmos3-Nano-Transfer-Auto"]
        assert "nvidia/Cosmos3-Nano-Transfer-Auto" not in (
            PIPELINE_REGISTRY["Cosmos3OmniMoTPipeline"].hf_ids
        )

    def test_multiview_fallback_never_reaches_omni_pipeline(self, tmp_path):
        """The substring fallback (used for unregistered class names) routes multiview
        checkpoints to the multiview pipeline as well."""
        assert "Cosmos3MultiviewExportPipeline" not in PIPELINE_REGISTRY
        assert (
            self._detect(tmp_path, "Cosmos3MultiviewExportPipeline") == "Cosmos3MultiviewPipeline"
        )

    @pytest.mark.parametrize("class_name", ["Cosmos3OmniPipeline", "Cosmos3OmniMoTPipeline"])
    def test_existing_cosmos3_class_names_unchanged(self, tmp_path, class_name):
        assert self._detect(tmp_path, class_name) == "Cosmos3OmniMoTPipeline"
        assert PIPELINE_REGISTRY["Cosmos3OmniMoTPipeline"].pipeline_cls is Cosmos3OmniMoTPipeline

    def test_omni_pipeline_rejects_multiview_transformer(self):
        config = SimpleNamespace(primary_pretrained_config=_reduced_multiview_config())
        with pytest.raises(ValueError, match="Cosmos3MultiviewPipeline"):
            Cosmos3OmniMoTPipeline(config)

    def test_multiview_pipeline_rejects_non_multiview_transformer(self):
        cfg = _reduced_multiview_config(backbone_type=None)
        config = SimpleNamespace(primary_pretrained_config=cfg)
        with pytest.raises(ValueError, match=COSMOS3_MULTIVIEW_BACKBONE_TYPE):
            Cosmos3MultiviewPipeline(config)

    def test_generation_refuses_before_policy_validation(self):
        pipeline = object.__new__(Cosmos3MultiviewPipeline)
        pipeline.multiview_attention = None
        with pytest.raises(RuntimeError, match="attention policy"):
            pipeline.infer(None)

    def test_forward_takes_a_resolved_request(self):
        pipeline = object.__new__(Cosmos3MultiviewPipeline)
        with pytest.raises(TypeError, match="Cosmos3MultiviewRequest"):
            pipeline.forward("x")


# ---------------------------------------------------------------------------
# Root policy is validated before any weights are loaded
# ---------------------------------------------------------------------------


def _write_multiview_checkpoint(tmp_path, root_config) -> str:
    """Diffusers layout of a reduced multiview checkpoint (configs only, no weight files)."""
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Cosmos3MultiviewPipeline",
                "transformer": ["diffusers", "Cosmos3OmniTransformer"],
            }
        )
    )
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    transformer_config = dict(vars(_reduced_multiview_config()))
    transformer_config["_class_name"] = "Cosmos3OmniTransformer"
    (transformer_dir / "config.json").write_text(json.dumps(transformer_config))
    if root_config is not None:
        (tmp_path / "config.json").write_text(json.dumps(root_config))
    return str(tmp_path)


def _pipeline_from_config(checkpoint_dir: str) -> Cosmos3MultiviewPipeline:
    config = DiffusionPipelineConfig.from_pretrained(checkpoint_dir, device="cpu")
    pipeline = AutoPipeline.from_config(config, checkpoint_dir)
    assert isinstance(pipeline, Cosmos3MultiviewPipeline)
    return pipeline


def _unsupported_root_config() -> dict:
    root = _root_config()
    root["per_view_captions"] = False
    return root


def _legacy_frame_window_root_config() -> dict:
    root = _root_config()
    mask = root["model"]["config"]["multiview_attention"]["mask"]
    del mask["same_view_temporal_window"]
    mask["sensor_to_sensor_window"] = 3
    return root


# Weight loading that reaches Linear weight copies runs on CUDA.
_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class TestRootPolicyBeforeWeights:
    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "root_config,error,match",
        [
            (None, FileNotFoundError, "config.json"),
            (_unsupported_root_config(), ValueError, "per_view_captions"),
            (_legacy_frame_window_root_config(), ValueError, "frame-count windows"),
        ],
    )
    def test_bad_root_policy_raises_before_weight_files_are_read(
        self, tmp_path, monkeypatch, root_config, error, match
    ):
        checkpoint_dir = _write_multiview_checkpoint(tmp_path, root_config)
        reads = []
        monkeypatch.setattr(
            BasePipeline, "load_transformer_weights", lambda self, path: reads.append(path)
        )
        pipeline = _pipeline_from_config(checkpoint_dir)
        with pytest.raises(error, match=match):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []
        assert pipeline.multiview_attention is None
        assert pipeline.transformer.multiview_attention is None

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "root_config", [None, _unsupported_root_config(), _legacy_frame_window_root_config()]
    )
    def test_from_config_then_load_weights_refuses_unvalidated_policy(
        self, tmp_path, monkeypatch, root_config
    ):
        checkpoint_dir = _write_multiview_checkpoint(tmp_path, root_config)
        pipeline = _pipeline_from_config(checkpoint_dir)
        loads = []
        monkeypatch.setattr(pipeline.transformer, "load_weights", loads.append)
        sd = _multiview_state_dict(_reduced_multiview_config())
        with pytest.raises(RuntimeError, match="root config.json"):
            pipeline.load_weights(sd)
        assert loads == []
        with pytest.raises(RuntimeError, match="root config.json"):
            pipeline.load_standard_components(checkpoint_dir, torch.device("cpu"))

    @pytest.mark.cpu_only
    def test_transformer_refuses_weights_without_policy(self):
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        sd = _multiview_state_dict(_reduced_multiview_config())
        with pytest.raises(RuntimeError, match="root config.json"):
            model.load_weights(sd)
        assert model.multiview_attention is None

    @pytest.mark.cpu_only
    def test_policy_is_installed_on_every_quant_variant_before_weights_load(
        self, tmp_path, monkeypatch
    ):
        """With quant_config.ignore_steps the pipeline holds a quantized and a BF16 Linear
        transformer; both carry the validated policy before load_transformer_quant_weights."""
        checkpoint_dir = _write_multiview_checkpoint(tmp_path, _root_config())
        _write_shards(tmp_path / "transformer", *_clean_shards())
        monkeypatch.setattr(BasePipeline, "load_transformer_weights", lambda self, path: {})
        pipeline = _pipeline_from_config(checkpoint_dir)
        quantized = pipeline.transformer
        bf16 = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        dispatcher = TransformerQuantDispatcher(TransformerQuantSchedule(frozenset({0})))
        dispatcher.add(False, quantized)
        dispatcher.add(True, bf16)
        pipeline._transformer_quant_dispatchers = nn.ModuleDict({"transformer": dispatcher})

        pipeline.load_transformer_weights(checkpoint_dir)
        assert pipeline.multiview_attention is not None
        variants = dict(dispatcher.models())
        assert set(variants) == {"quantized", "bf16"}
        assert all(
            model.multiview_attention is pipeline.multiview_attention for model in variants.values()
        )

        # Record the policy each variant holds when its weights are loaded.
        policies_at_load = {}
        for name, model in variants.items():
            model.load_weights = lambda weights, name=name, model=model: (
                policies_at_load.setdefault(name, model.multiview_attention)
            )
            model.post_load_weights = lambda: None
        pipeline.load_transformer_quant_weights({})
        assert policies_at_load == {
            "quantized": pipeline.multiview_attention,
            "bf16": pipeline.multiview_attention,
        }

        # A variant without the policy refuses its weights before any is copied.
        del bf16.load_weights
        bf16.multiview_attention = None
        with pytest.raises(RuntimeError, match="root config.json"):
            pipeline.load_transformer_quant_weights(
                _multiview_state_dict(_reduced_multiview_config())
            )

    @_NEEDS_CUDA
    def test_valid_policy_is_validated_first_then_weights_load(self, tmp_path, monkeypatch):
        checkpoint_dir = _write_multiview_checkpoint(tmp_path, _root_config())
        _write_shards(tmp_path / "transformer", *_clean_shards())
        sd = _multiview_state_dict(_reduced_multiview_config())
        policies_at_read = []

        def read_weights(self, path):
            policies_at_read.append(self.multiview_attention)
            return dict(sd)

        monkeypatch.setattr(BasePipeline, "load_transformer_weights", read_weights)
        pipeline = _pipeline_from_config(checkpoint_dir)
        weights = pipeline.load_transformer_weights(checkpoint_dir)
        assert len(policies_at_read) == 1
        assert policies_at_read[0] is not None
        assert policies_at_read[0].attention_scope == "decomposed"
        assert pipeline.transformer.multiview_attention is pipeline.multiview_attention
        pipeline.load_weights(weights)
        torch.testing.assert_close(
            pipeline.transformer.rig_view_embed.weight.cpu(), sd["rig_view_embed.weight"]
        )
        pipeline.load_standard_components(
            checkpoint_dir,
            torch.device("cpu"),
            skip_components=[PipelineComponent.TOKENIZER, PipelineComponent.VAE],
        )
        # The synthetic root config declares no flow inference schedule: reference defaults.
        assert (pipeline.num_train_timesteps, pipeline.config_flow_shift) == (1000, 1.0)
        assert pipeline.vlm_use_system_prompt is False


# ---------------------------------------------------------------------------
# Shard layout is validated from safetensors headers before any weights are read
# ---------------------------------------------------------------------------

_SHARD_A = "diffusion_pytorch_model-00001-of-00002.safetensors"
_SHARD_B = "diffusion_pytorch_model-00002-of-00002.safetensors"


def _write_shards(transformer_dir, shards: dict, weight_map=None) -> None:
    from safetensors.torch import save_file

    for filename, tensors in shards.items():
        save_file(tensors, str(transformer_dir / filename))
    if weight_map is not None:
        (transformer_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )


def _clean_shards() -> tuple:
    shards = {
        _SHARD_A: {"rig_view_embed.weight": torch.zeros(4, 8), "a.weight": torch.ones(2)},
        _SHARD_B: {"b.weight": torch.full((3,), 2.0), "c.weight": torch.full((5,), 3.0)},
    }
    weight_map = {key: filename for filename, ts in shards.items() for key in ts}
    return shards, weight_map


@pytest.mark.cpu_only
class TestShardLayoutBeforeWeights:
    @staticmethod
    def _pipeline_and_reads(tmp_path, monkeypatch):
        checkpoint_dir = _write_multiview_checkpoint(tmp_path, _root_config())
        pipeline = _pipeline_from_config(checkpoint_dir)
        reads = []
        original_load_file = WeightLoader._load_file

        def recording_load_file(self, filepath):
            reads.append(os.path.basename(filepath))
            return original_load_file(self, filepath)

        monkeypatch.setattr(WeightLoader, "_load_file", recording_load_file)
        return checkpoint_dir, pipeline, reads

    @pytest.mark.parametrize("with_index", [False, True])
    def test_duplicate_tensor_across_shards_raises_before_reads(
        self, tmp_path, monkeypatch, with_index
    ):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        shards, weight_map = _clean_shards()
        shards[_SHARD_B]["rig_view_embed.weight"] = torch.ones(4, 8)
        _write_shards(tmp_path / "transformer", shards, weight_map if with_index else None)
        match = rf"'rig_view_embed\.weight' is stored in both .*{_SHARD_A} and .*{_SHARD_B}"
        with pytest.raises(ValueError, match=match):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    def test_index_misassigned_tensor_raises_before_reads(self, tmp_path, monkeypatch):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        shards, weight_map = _clean_shards()
        # The index assigns b.weight to shard A, but shard B stores it.
        weight_map["b.weight"] = _SHARD_A
        _write_shards(tmp_path / "transformer", shards, weight_map)
        with pytest.raises(ValueError, match=rf"{_SHARD_A} does not match.*\['b\.weight'\]"):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    def test_index_listing_missing_shard_raises_before_reads(self, tmp_path, monkeypatch):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        shards, weight_map = _clean_shards()
        del shards[_SHARD_B]
        _write_shards(tmp_path / "transformer", shards, weight_map)
        with pytest.raises(ValueError, match=rf"{_SHARD_B}.*does not exist"):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    @pytest.mark.parametrize("with_index", [False, True])
    def test_clean_shards_pass_and_load(self, tmp_path, monkeypatch, with_index):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        shards, weight_map = _clean_shards()
        _write_shards(tmp_path / "transformer", shards, weight_map if with_index else None)
        weights = pipeline.load_transformer_weights(checkpoint_dir)["transformer"]
        assert sorted(reads) == [_SHARD_A, _SHARD_B]
        assert sorted(weights) == sorted(weight_map)
        for tensors in shards.values():
            for key, tensor in tensors.items():
                torch.testing.assert_close(weights[key], tensor)

    def test_bin_only_weight_files_raise_before_reads(self, tmp_path, monkeypatch):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        torch.save({"a.weight": torch.ones(2)}, str(tmp_path / "transformer" / "model.bin"))
        with pytest.raises(ValueError, match=r"must store weights as \.safetensors.*model\.bin"):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    def test_index_naming_bin_shard_raises_before_reads(self, tmp_path, monkeypatch):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        shards, weight_map = _clean_shards()
        del shards[_SHARD_B]
        torch.save({"b.weight": torch.ones(3)}, str(tmp_path / "transformer" / "shard.bin"))
        weight_map["b.weight"] = weight_map["c.weight"] = "shard.bin"
        _write_shards(tmp_path / "transformer", shards, weight_map)
        with pytest.raises(ValueError, match=r"must store weights as \.safetensors.*shard\.bin"):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    def test_no_weight_files_raise(self, tmp_path, monkeypatch):
        checkpoint_dir, pipeline, reads = self._pipeline_and_reads(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="No weight files found"):
            pipeline.load_transformer_weights(checkpoint_dir)
        assert reads == []

    def test_single_file_checkpoint_passes(self, tmp_path):
        from safetensors.torch import save_file

        save_file({"a.weight": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        validate_safetensors_shard_layout(tmp_path)


# ---------------------------------------------------------------------------
# Config recipe
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestRecipe:
    def test_backbone_type_resolves_multiview_recipe(self):
        assert resolve_arch_recipe(_reduced_multiview_config()) is MULTIVIEW_RECIPE

    @pytest.mark.parametrize(
        "key,value",
        [
            ("hidden_act", "relu2"),
            ("qk_norm_for_text", False),
            ("use_und_k_norm_for_gen", True),
            ("sound_gen", True),
            ("action_gen", True),
            ("attention_bias", True),
            ("latent_channel", 16),
            ("latent_patch_size", 1),
        ],
    )
    def test_contradicting_flag_raises(self, key, value):
        with pytest.raises(ValueError, match=key):
            resolve_arch_recipe(_reduced_multiview_config(**{key: value}))


# ---------------------------------------------------------------------------
# Attention Q/K norm rounding
# ---------------------------------------------------------------------------

_QWEN3_OVERRIDES = {"backbone_type": None}
_NEMOTRON_DENSE_OVERRIDES = {
    "backbone_type": COSMOS3_EDGE_BACKBONE_TYPE,
    "hidden_act": "relu2",
    "qk_norm_for_text": False,
    "use_und_k_norm_for_gen": True,
    "rms_norm_eps": 1e-5,
}


def _canonical_qk_rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Op-for-op copy of the reference Qwen3-VL text RMSNorm used for Q/K norms."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


def _checkpoint_like_qk_norm_weight(norm: str, seed: int, size: int = 128) -> torch.Tensor:
    """Float32 Q/K RMSNorm weight of ``size`` drawn with the checkpoint statistics of the
    ``layers.*.self_attn.<norm>.weight`` group: ``"norm_q"`` / ``"norm_k"`` (understanding
    tower) or ``"norm_added_q"`` / ``"norm_added_k"`` (gen tower)."""
    key = f"layers.0.self_attn.{norm}.weight"
    return checkpoint_like_weights({key: (size,)}, seed=seed)[key]


class TestQKNormRounding:
    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "overrides,recipe,expected_cls",
        [
            ({}, MULTIVIEW_RECIPE, Cosmos3FusedQKRMSNorm),
            (_QWEN3_OVERRIDES, QWEN3_RECIPE, NemotronRMSNorm),
            (_NEMOTRON_DENSE_OVERRIDES, NEMOTRON_DENSE_RECIPE, NemotronRMSNorm),
        ],
        ids=["multiview", "qwen3", "nemotron_dense"],
    )
    def test_recipe_selects_qk_norm(self, overrides, recipe, expected_cls):
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config(**overrides)))
        assert model.recipe is recipe
        assert recipe.qk_norm_downcast_before_weight is (recipe is MULTIVIEW_RECIPE)
        for layer in model.language_model.layers:
            attn = layer.self_attn
            if recipe.und_qk_norm:
                assert type(attn.norm_q) is expected_cls
                assert type(attn.norm_k) is expected_cls
            else:
                assert attn.norm_q is None and attn.norm_k is None
            if recipe.use_und_k_norm_for_gen:
                assert type(attn.k_norm_und_for_gen) is NemotronRMSNorm
            else:
                assert attn.k_norm_und_for_gen is None
        for layer in model.gen_layers:
            assert type(layer.cross_attention.norm_q) is expected_cls
            assert type(layer.cross_attention.norm_k) is expected_cls

    @pytest.mark.parametrize(
        "device",
        [
            pytest.param("cpu", marks=pytest.mark.cpu_only),
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
            ),
        ],
    )
    @pytest.mark.parametrize("num_heads", [32, 8], ids=["q_heads", "kv_heads"])
    def test_op_for_op_qk_norm_is_bitwise_reference(self, device, num_heads):
        """bf16 [B, S, H, 128] inputs: the op-for-op parent ``Qwen3VLTextRMSNorm`` (the
        fallback of the fused multiview Q/K norm) equals the reference formula bit for bit;
        on CUDA the float32-weight-multiply ``NemotronRMSNorm`` does not."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(0)
        x = (torch.randn(2, 1024, num_heads, 128, generator=generator) * 3.0).to(
            device=device, dtype=torch.bfloat16
        )
        norm_group = "norm_q" if num_heads == 32 else "norm_k"
        weight = _checkpoint_like_qk_norm_weight(norm_group, seed=0).to(device)

        norm = Qwen3VLTextRMSNorm(hidden_size=128, eps=eps, dtype=torch.bfloat16).to(device)
        norm.weight.data.copy_(weight)
        norm.post_load_weights()
        assert norm.weight.dtype == torch.bfloat16

        expected = _canonical_qk_rms_norm(x, weight.to(torch.bfloat16), eps)
        actual = norm(x)
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, expected)

        if device != "cuda":
            return
        nemotron = NemotronRMSNorm(hidden_size=128, eps=eps, dtype=torch.bfloat16).to(device)
        nemotron.weight.data.copy_(weight)
        nemotron.post_load_weights()
        assert not torch.equal(nemotron(x), expected)

    @pytest.mark.cpu_only
    def test_fused_norm_cpu_falls_back_to_canonical(self):
        """On CPU the fused norm runs the op-for-op forward, which is bitwise canonical."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(0)
        x = (torch.randn(1, 64, 4, 128, generator=generator) * 3.0).to(torch.bfloat16)
        weight = _checkpoint_like_qk_norm_weight("norm_k", seed=0)
        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cpu")
        with torch.no_grad():
            actual = norm(x)
        assert torch.equal(actual, _canonical_qk_rms_norm(x, weight.to(torch.bfloat16), eps))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize(
        "shape,layout",
        [
            ((1, 1, 1, 128), "contiguous"),
            ((1, 2, 1, 128), "contiguous"),
            ((1, 17, 1, 128), "contiguous"),
            ((1, 100, 1, 128), "contiguous"),
            ((1, 1000, 1, 128), "contiguous"),
            ((1, 25, 4, 128), "contiguous"),
            ((1, 1024, 8, 128), "permuted"),
            ((2, 1024, 8, 128), "contiguous"),
            ((1, 6240, 32, 128), "qkv_slice"),
            ((1, 6240, 8, 128), "qkv_slice"),
        ],
        ids=[
            "rows_1",
            "rows_2",
            "rows_17",
            "rows_100",
            "rows_1000",
            "rows_100_4_heads",
            "dense_permuted",
            "batch_2",
            "qkv_q_slice_1cam_480p",
            "qkv_k_slice_1cam_480p",
        ],
    )
    def test_fused_norm_matches_parent_cuda(self, shape, layout, monkeypatch):
        """Admitted bf16 [B, S, H, 128] layouts (few rows, a dense
        ``[B, H, S, 128].transpose(1, 2)`` view, batch > 1, and the 480p 61-frame gen-tower
        Q or K slice of a fused [1, S, (32 + 8 + 8) * 128] QKV projection with the gen-tower
        norm weights): the fused kernel runs and its output is bitwise equal to the parent's
        op-for-op forward."""
        eps = 1e-6
        batch, seq_len, num_heads, head_dim = shape
        q_heads, kv_heads = 32, 8
        generator = torch.Generator(device="cpu").manual_seed(seq_len * num_heads + batch)
        if layout == "qkv_slice":
            norm_group = "norm_added_q" if num_heads == q_heads else "norm_added_k"
        else:
            norm_group = "norm_k"
        weight = _checkpoint_like_qk_norm_weight(
            norm_group, seed=seq_len * num_heads + batch, size=head_dim
        )
        if layout == "permuted":
            x = torch.randn(batch, num_heads, seq_len, head_dim, generator=generator) * 3.0
            x = x.to(device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            assert not x.is_contiguous() and x.stride(-1) == 1
        elif layout == "qkv_slice":
            qkv_dim = (q_heads + 2 * kv_heads) * head_dim
            qkv = torch.randn(batch, seq_len, qkv_dim, generator=generator) * 3.0
            qkv = qkv.to(device="cuda", dtype=torch.bfloat16)
            start = 0 if num_heads == q_heads else q_heads * head_dim
            x = qkv[..., start : start + num_heads * head_dim].unflatten(-1, (num_heads, head_dim))
            assert not x.is_contiguous() and x.stride(-1) == 1
        else:
            x = (torch.randn(shape, generator=generator) * 3.0).to("cuda", torch.bfloat16)
        assert x.shape == shape

        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cuda")
        assert cosmos3_qk_rms_norm_supported(x, norm.weight)
        fused_calls = _count_fused_qk_norm_calls(monkeypatch)
        with torch.no_grad():
            actual = norm(x)
            assert len(fused_calls) == 1
            expected = Qwen3VLTextRMSNorm.forward(norm, x)
        assert actual.dtype == torch.bfloat16 and actual.shape == x.shape
        # Bit patterns, so that +0 and -0 differ.
        num_mismatches = int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        assert num_mismatches == 0, f"{num_mismatches} / {actual.numel()} mismatches"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize(
        "shape,x_dtype,weight_dtype",
        [
            ((1, 64, 4, 128), torch.bfloat16, torch.float32),
            ((1, 64, 4, 128), torch.float16, torch.bfloat16),
            ((1, 64, 4, 64), torch.bfloat16, torch.bfloat16),
            ((1, 64, 4, 96), torch.bfloat16, torch.bfloat16),
            ((1, 64, 4, 512), torch.bfloat16, torch.bfloat16),
            ((1, 2, 32, 4, 128), torch.bfloat16, torch.bfloat16),
            ((64, 4, 128), torch.bfloat16, torch.bfloat16),
            ((256, 128), torch.bfloat16, torch.bfloat16),
        ],
        ids=[
            "fp32_weight",
            "fp16_x",
            "head_dim_64",
            "head_dim_96",
            "head_dim_512",
            "5d_x",
            "3d_x",
            "2d_x",
        ],
    )
    def test_fused_norm_unsupported_falls_back_cuda(
        self, shape, x_dtype, weight_dtype, monkeypatch
    ):
        """Operands the kernel does not support (the custom op raises ``ValueError`` on them)
        run the op-for-op parent forward, which is bitwise canonical."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(5)
        weight = _checkpoint_like_qk_norm_weight("norm_k", seed=5, size=shape[-1])
        x = (torch.randn(shape, generator=generator) * 3.0).to("cuda", x_dtype)
        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cuda", weight_dtype)
        assert norm.weight.dtype == weight_dtype
        assert not cosmos3_qk_rms_norm_supported(x, norm.weight)
        fused_calls = _count_fused_qk_norm_calls(monkeypatch)
        with torch.no_grad():
            actual = norm(x)
            expected = _canonical_qk_rms_norm(x, norm.weight, eps)
            parent = Qwen3VLTextRMSNorm.forward(norm, x)
        assert fused_calls == []
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
        assert torch.equal(actual, parent)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_fused_norm_non_unit_last_stride_falls_back_cuda(self, monkeypatch):
        """A dense permuted bf16 ``[..., 128]`` view whose last dim is not stride 1 is not
        supported: the fused op is not called (and raises if called directly), and the
        output is bitwise the parent's op-for-op forward."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(6)
        weight = _checkpoint_like_qk_norm_weight("norm_k", seed=6)
        base = (torch.randn(1, 64, 128, 4, generator=generator) * 3.0).to("cuda", torch.bfloat16)
        x = base.permute(0, 1, 3, 2)
        assert x.shape == (1, 64, 4, 128) and x.stride(-1) == 4
        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cuda")
        assert not cosmos3_qk_rms_norm_supported(x, norm.weight)
        fused_calls = _count_fused_qk_norm_calls(monkeypatch)
        with torch.no_grad():
            actual = norm(x)
            expected = Qwen3VLTextRMSNorm.forward(norm, x)
        assert fused_calls == []
        assert torch.equal(actual, expected)
        with pytest.raises(ValueError, match="cosmos3_qk_rms_norm expects"):
            cosmos3_qk_rms_norm(x, norm.weight.detach(), eps)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_fused_norm_grad_enabled_falls_back_cuda(self, monkeypatch):
        """With autograd recording (weight is a Parameter), the op-for-op forward runs."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(2)
        x = (torch.randn(1, 64, 4, 128, generator=generator) * 3.0).to("cuda", torch.bfloat16)
        weight = _checkpoint_like_qk_norm_weight("norm_k", seed=2)
        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cuda")
        fused_calls = _count_fused_qk_norm_calls(monkeypatch)
        with torch.enable_grad():
            actual = norm(x)
        assert fused_calls == []
        assert actual.requires_grad
        assert torch.equal(actual.detach(), _canonical_qk_rms_norm(x, norm.weight.detach(), eps))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_fused_norm_torch_compile_cuda(self):
        """Under ``torch.compile(fullgraph=True)`` the norm traces through the custom op and
        gives the eager fused result bit for bit."""
        eps = 1e-6
        generator = torch.Generator(device="cpu").manual_seed(4)
        weight = _checkpoint_like_qk_norm_weight("norm_q", seed=4)
        qkv = (torch.randn(1, 200, 48 * 128, generator=generator) * 3.0).to("cuda", torch.bfloat16)
        q = qkv[..., : 32 * 128].unflatten(-1, (32, 128))
        norm = _post_loaded_qk_norm(Cosmos3FusedQKRMSNorm, weight, eps, "cuda")
        compiled = torch.compile(norm, fullgraph=True)
        with torch.no_grad():
            assert torch.equal(compiled(q), norm(q))

        # The traced graph calls the fused custom op, not the op-for-op fallback.
        graphs = []

        def record(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        torch._dynamo.reset()
        recorded = torch.compile(norm, backend=record, fullgraph=True)
        with torch.no_grad():
            assert torch.equal(recorded(q), norm(q))
        targets = [
            str(node.target)
            for gm in graphs
            for node in gm.graph.nodes
            if node.op == "call_function"
        ]
        assert graphs and any("trtllm.cosmos3_qk_rms_norm" in t for t in targets), targets


def _post_loaded_qk_norm(
    cls: type[Qwen3VLTextRMSNorm],
    weight: torch.Tensor,
    eps: float,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
) -> Qwen3VLTextRMSNorm:
    norm = cls(hidden_size=weight.numel(), eps=eps, dtype=dtype).to(device)
    norm.weight.data.copy_(weight)
    norm.post_load_weights()
    return norm


def _count_fused_qk_norm_calls(monkeypatch) -> list[tuple[int, ...]]:
    """Record the input shape of every ``cosmos3_qk_rms_norm`` call made by the Q/K norm."""
    calls = []
    fused = transformer_cosmos3.cosmos3_qk_rms_norm

    def counting(x, weight, eps):
        calls.append(tuple(x.shape))
        return fused(x, weight, eps)

    monkeypatch.setattr(transformer_cosmos3, "cosmos3_qk_rms_norm", counting)
    return calls


@pytest.mark.cpu_only
class TestRigConfig:
    def test_synthetic_block_parses(self):
        rig = parse_multiview_rig_config(_multiview_block())
        assert rig.cameras == tuple(_CAMERA_IDS)
        assert dict(rig.camera_ids) == _CAMERA_IDS
        assert rig.lidar_id == 11
        assert rig.num_embeddings == 12
        assert rig.cross_view_past_window_seconds == 0.4
        assert rig.declares_lidar

    @pytest.mark.parametrize(
        "path,value,match",
        [
            (("cameras",), [], "cameras"),
            (("cameras",), ["camera_front_wide_120fov"] * 2, "duplicates"),
            (("rig_view_embedding",), _DROP, "rig_view_embedding"),
            (("rig_view_embedding", "num_embeddings"), 1, "num_embeddings"),
            (("rig_view_embedding", "lidar_id"), 10, "lidar_id"),
            (_RIG_FRONT_WIDE, 11, "reserved for LiDAR"),
            (_RIG_FRONT_WIDE, 1, "not unique"),
            (_RIG_FRONT_WIDE, -1, "reserved for LiDAR"),
            (_RIG_FRONT_WIDE, "0", "reserved for LiDAR"),
            (
                ("rig_view_embedding", "camera_ids", "camera_cross_left_120fov"),
                _DROP,
                "exactly the listed cameras",
            ),
            (("cross_view_past_window_seconds",), -0.4, "past_window"),
            (("cross_view_past_window_seconds",), _DROP, "past_window"),
        ],
    )
    def test_invalid_block_raises(self, path, value, match):
        block = _multiview_block()
        _mutate(block, path, value)
        with pytest.raises(ValueError, match=match):
            parse_multiview_rig_config(block)

    def test_missing_block_raises(self):
        with pytest.raises(ValueError, match="multiview"):
            parse_multiview_rig_config(None)

    def test_transformer_without_multiview_block_raises(self):
        with pytest.raises(ValueError, match="multiview"):
            Cosmos3VFMTransformer(_model_config(_reduced_multiview_config(multiview=None)))


_MV = ("model", "config", "multiview_attention")
_MASK = _MV + ("mask",)
_WINDOW = _MASK + ("cross_view_temporal_window",)
_SAME_VIEW = _MASK + ("same_view_temporal_window",)


@pytest.mark.cpu_only
class TestAttentionPolicy:
    def test_synthetic_root_config_parses(self):
        rig = parse_multiview_rig_config(_multiview_block())
        policy = parse_multiview_attention_policy(_root_config(), rig)
        assert policy.joint_attn_implementation == "multiview"
        assert policy.backend == "maskless"
        assert policy.attention_scope == "decomposed"
        assert policy.geometry_position_encoding == "baseline"
        assert policy.cross_view_window_bounds == (-0.4, 0.0)
        assert policy.cross_view_window_includes_first_frame is False
        assert policy.control_attends_sensor is True
        assert policy.lidar_attends_captions is True
        assert policy.per_view_captions is True
        assert policy.per_view_caption_task == "av_joint_camera_lidar_transfer"

    @pytest.mark.parametrize(
        "path,value,match",
        [
            # Values the reference supports but this implementation does not.
            (("model", "config", "joint_attn_implementation"), "two_way", "joint_attn"),
            # Absent fields take the reference default, which is unsupported here.
            (("model", "config", "joint_attn_implementation"), _DROP, "joint_attn"),
            (_MV + ("backend",), "flex_triton", "backend"),
            (_MV + ("backend",), _DROP, "backend"),
            (_MV + ("geometry_position_encoding",), "prope", "geometry_position_encoding"),
            (_MV + ("maskless_cross_view_band_radius",), 1, "band_radius"),
            (_MV + ("maskless_cross_view_include_frame_zero",), True, "include_frame_zero"),
            (_MV + ("maskless_cross_view_attends_action",), True, "attends_action"),
            (_MV + ("maskless_cross_view_band_keys",), "nearby", "band_keys"),
            (_MASK + ("attention_scope",), "all_views", "attention_scope"),
            (_MASK + ("attention_scope",), _DROP, "attention_scope"),
            (_MASK + ("control_attends_sensor",), False, "control_attends_sensor"),
            (_MASK + ("control_attends_sensor",), _DROP, "control_attends_sensor"),
            (_MASK + ("control_attends_sensor",), 1, "control_attends_sensor"),
            (_MASK + ("lidar_attends_captions",), False, "lidar_attends_captions"),
            (_WINDOW + ("bounds",), [-0.2, 0.2], "bounds"),
            (_WINDOW + ("bounds",), [-0.8, 0.0], "bounds"),
            (_WINDOW + ("bounds",), None, "bounds"),
            (_WINDOW + ("bounds",), [0.0, -0.4], "start <= end"),
            (_WINDOW + ("includes_first_frame",), True, "includes_first_frame"),
            (_SAME_VIEW + ("sensor_to_sensor_bounds",), [-0.4, 0.0], "sensor_to_sensor"),
            (_SAME_VIEW + ("control_to_sensor_bounds",), [-0.4, 0.0], "control_to_sensor"),
            (
                ("model", "config", "diffusion_expert_config", "num_view_embeddings"),
                11,
                "num_view_embeddings",
            ),
            (("per_view_captions",), False, "per_view_captions"),
            (("per_view_captions",), _DROP, "per_view_captions"),
            (("model", "config", "multiview_attention"), _DROP, "multiview_attention"),
        ],
    )
    def test_unsupported_value_raises(self, path, value, match):
        root = _root_config()
        _mutate(root, path, value)
        rig = parse_multiview_rig_config(_multiview_block())
        with pytest.raises(ValueError, match=match):
            parse_multiview_attention_policy(root, rig)

    def test_window_must_match_transformer_rig(self):
        block = _multiview_block()
        block["cross_view_past_window_seconds"] = 0.2
        rig = parse_multiview_rig_config(block)
        with pytest.raises(ValueError, match="cross_view_past_window_seconds"):
            parse_multiview_attention_policy(_root_config(), rig)

    def test_missing_root_config_raises(self, tmp_path):
        rig = parse_multiview_rig_config(_multiview_block())
        with pytest.raises(FileNotFoundError, match="config.json"):
            load_multiview_attention_policy(str(tmp_path), rig)

    @pytest.mark.parametrize(
        "path",
        [
            _MV + ("new_attention_knob",),
            _MASK + ("new_mask_rule",),
            _WINDOW + ("extra",),
            _SAME_VIEW + ("extra",),
        ],
    )
    def test_unknown_key_raises(self, path):
        root = _root_config()
        _mutate(root, path, True)
        rig = parse_multiview_rig_config(_multiview_block())
        with pytest.raises(ValueError, match=f"unrecognized key.*{path[-1]}"):
            parse_multiview_attention_policy(root, rig)

    def test_serialization_tags_and_dropped_legacy_key_are_accepted(self):
        root = _root_config()
        for path in (_MV, _MASK, _WINDOW, _SAME_VIEW):
            _mutate(root, path + ("_type",), "saved_config_type")
        # The reference drops this saved key because nothing reads it.
        _mutate(root, _MV + ("deduplicate_cross_view",), True)
        rig = parse_multiview_rig_config(_multiview_block())
        policy = parse_multiview_attention_policy(root, rig)
        assert policy.cross_view_window_bounds == (-0.4, 0.0)

    @staticmethod
    def _parse_with(*edits):
        root = _root_config()
        for path, value in edits:
            _mutate(root, path, value)
        return parse_multiview_attention_policy(
            root, parse_multiview_rig_config(_multiview_block())
        )

    @pytest.mark.parametrize(
        "saved_window,expected",
        [(0.4, (-0.4, 0.0)), ([-0.4, 0.0], (-0.4, 0.0))],
    )
    def test_saved_cross_view_window_is_upgraded(self, saved_window, expected):
        policy = self._parse_with(
            (_WINDOW, _DROP),
            (_MASK + ("decomposed_temporal_window_seconds",), saved_window),
            (_MASK + ("decomposed_temporal_window_includes_first_frame",), False),
        )
        assert policy.cross_view_window_bounds == expected
        assert policy.cross_view_window_includes_first_frame is False

    @pytest.mark.parametrize(
        "edits,match",
        [
            # Upgraded, then unsupported: unwindowed, or a window wider than the rig's.
            (((_WINDOW, _DROP),), "bounds"),
            (
                ((_WINDOW, _DROP), (_MASK + ("decomposed_temporal_window_seconds",), 0.8)),
                "bounds",
            ),
            (
                ((_WINDOW, _DROP), (_MASK + ("decomposed_temporal_window_seconds",), -1)),
                "non-negative",
            ),
            (
                (
                    (_WINDOW, _DROP),
                    (_MASK + ("decomposed_temporal_window_seconds",), 0.4),
                    (_MASK + ("decomposed_temporal_window_includes_first_frame",), True),
                ),
                "includes_first_frame",
            ),
            # The earlier keys alongside the current block contradict it.
            (((_MASK + ("decomposed_temporal_window_seconds",), 0.4),), "sets both"),
            (
                ((_MASK + ("decomposed_temporal_window_includes_first_frame",), True),),
                "sets both",
            ),
        ],
    )
    def test_saved_cross_view_window_rejections(self, edits, match):
        with pytest.raises(ValueError, match=match):
            self._parse_with(*edits)

    @pytest.mark.parametrize(
        "legacy_key",
        [
            "sensor_to_sensor_window",
            "sensor_to_control_window",
            "control_to_control_window",
            "control_to_sensor_window",
        ],
    )
    @pytest.mark.parametrize("keep_current_block", [False, True])
    def test_saved_frame_count_window_raises(self, legacy_key, keep_current_block):
        edits = [(_MASK + (legacy_key,), 2)]
        if not keep_current_block:
            edits.append((_SAME_VIEW, _DROP))
        with pytest.raises(ValueError, match=f"frame-count windows.*{legacy_key}"):
            self._parse_with(*edits)

    def test_saved_null_frame_count_windows_are_unwindowed(self):
        edits = [(_SAME_VIEW, _DROP)]
        for legacy_key in (
            "sensor_to_sensor_window",
            "sensor_to_control_window",
            "control_to_control_window",
            "control_to_sensor_window",
        ):
            edits.append((_MASK + (legacy_key,), None))
        policy = self._parse_with(*edits)
        assert policy.attention_scope == "decomposed"


# ---------------------------------------------------------------------------
# Strict weight loading (reduced config)
# ---------------------------------------------------------------------------


def _mapping(**sizes) -> SimpleNamespace:
    """The ``VisualGenMapping`` fields ``validate_multiview_parallelism`` reads."""
    fields = dict(
        cfg_size=1,
        tp_size=1,
        ring_size=1,
        ulysses_size=1,
        attn2d_row_size=1,
        attn2d_col_size=1,
    )
    fields.update(sizes)
    fields["cp_size"] = fields["ring_size"] * fields["attn2d_row_size"] * fields["attn2d_col_size"]
    return SimpleNamespace(**fields)


@pytest.mark.cpu_only
class TestMultiviewParallelism:
    @pytest.mark.parametrize(
        "sizes",
        [
            {},
            dict(cfg_size=2),
            dict(ulysses_size=2),
            dict(ulysses_size=8),
            dict(cfg_size=2, ulysses_size=4),
        ],
    )
    def test_supported_layouts_pass(self, sizes) -> None:
        validate_multiview_parallelism(_mapping(**sizes), 32, 8)
        validate_multiview_parallelism(None, 32, 8)

    @pytest.mark.parametrize("ulysses_size,warns", [(1, False), (2, False), (4, True), (8, True)])
    def test_ulysses_above_two_warns_experimental(self, monkeypatch, ulysses_size, warns) -> None:
        messages = []
        monkeypatch.setattr(
            transformer_cosmos3.logger,
            "warning_once",
            lambda message, *args, **kwargs: messages.append(message),
        )
        validate_multiview_parallelism(_mapping(ulysses_size=ulysses_size), 32, 8)
        if warns:
            assert len(messages) == 1
            assert f"ulysses_size={ulysses_size} is experimental" in messages[0]
        else:
            assert messages == []

    @pytest.mark.parametrize(
        "sizes,error,match",
        [
            (dict(cfg_size=3), ValueError, "cfg_size 1 or 2"),
            (dict(tp_size=2), NotImplementedError, "tensor parallelism"),
            (dict(ring_size=2), NotImplementedError, "context parallelism"),
            (dict(attn2d_row_size=2), NotImplementedError, "context parallelism"),
            (dict(ulysses_size=2, attn2d_col_size=2), NotImplementedError, "context parallelism"),
            (dict(ulysses_size=16), ValueError, "divisible by ulysses_size"),
            (dict(ulysses_size=3), ValueError, "divisible by ulysses_size"),
        ],
    )
    def test_unsupported_layouts_raise(self, sizes, error, match) -> None:
        with pytest.raises(error, match=match):
            validate_multiview_parallelism(_mapping(**sizes), 32, 8)

    @pytest.mark.parametrize(
        "mapping_kwargs,error,match",
        [
            # The reduced config has 4 query and 2 KV heads.
            (dict(world_size=4, ulysses_size=4), ValueError, "divisible by ulysses_size"),
            (dict(world_size=2, tp_size=2), NotImplementedError, "tensor parallelism"),
            (dict(world_size=2, ring_size=2), NotImplementedError, "context parallelism"),
            (dict(world_size=2, attn2d_row_size=2), NotImplementedError, "context parallelism"),
            (dict(world_size=3, cfg_size=3), ValueError, "cfg_size 1 or 2"),
        ],
    )
    def test_transformer_construction_rejects_unsupported_layouts(
        self, mapping_kwargs, error, match
    ) -> None:
        model_config = _model_config(_reduced_multiview_config())
        # No process group: the mapping only carries the sizes.
        model_config.visual_gen_mapping = VisualGenMapping(rank=0, **mapping_kwargs)
        with pytest.raises(error, match=match):
            Cosmos3VFMTransformer(model_config)

    def test_ulysses_head_block_is_the_process_group_rank(self, monkeypatch) -> None:
        # all_to_all_4d delivers the head block of the rank within the process group; the
        # caption K/V slice reads its rank from that same group.
        ulysses_group = object()
        attend = object()
        captured = {}
        exchanges = []

        def all_to_all_4d(x, scatter_dim, gather_dim, process_group):
            assert process_group is ulysses_group
            exchanges.append((scatter_dim, gather_dim))
            return x

        def local_heads(q, k, v, k_captions, v_captions, plan, *, rank, world_size, attend):
            captured.update(rank=rank, world_size=world_size, attend=attend)
            return q

        def group_query(name, value):
            def query(group=None):
                assert group is ulysses_group, f"{name} must query the Ulysses group"
                return value

            return query

        monkeypatch.setattr(transformer_cosmos3, "all_to_all_4d", all_to_all_4d)
        monkeypatch.setattr(transformer_cosmos3, "multiview_attention_local_heads", local_heads)
        monkeypatch.setattr(torch.distributed, "get_rank", group_query("get_rank", 3))
        monkeypatch.setattr(torch.distributed, "get_world_size", group_query("get_world_size", 4))
        attention = SimpleNamespace(
            _visual_gen_mapping=SimpleNamespace(
                ulysses_group=ulysses_group, ulysses_rank=1, ulysses_size=4
            ),
            # The kernel chosen at construction (multiview_attention_kernel).
            _multiview_attend=attend,
        )
        q = torch.randn(1, 6, 2, 8)
        out = Cosmos3CrossAttention._multiview_ulysses_attention(
            attention, q, q.clone(), q.clone(), None, None, plan=None
        )
        assert captured == dict(rank=3, world_size=4, attend=attend)
        # q, k, v sequence -> heads (scatter heads, gather tokens), then the inverse exchange.
        assert exchanges == [(2, 1)] * 3 + [(1, 2)]
        assert torch.equal(out, q.flatten(-2))


class TestStrictWeightLoading:
    # Cases whose load reaches Linear weight copies need CUDA and are skipped without it; only
    # the ones that are rejected before any weight is copied carry cpu_only.
    @staticmethod
    def _model() -> Cosmos3VFMTransformer:
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        model.multiview_attention = parse_multiview_attention_policy(
            _root_config(), model.multiview_rig
        )
        return model

    @_NEEDS_CUDA
    def test_rig_view_embed_is_constructed_and_loaded(self, monkeypatch):
        import tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 as tf_module

        infos = []
        monkeypatch.setattr(tf_module.logger, "info", infos.append)
        cfg = _reduced_multiview_config()
        sd = _multiview_state_dict(cfg)
        model = self._model()
        assert tuple(model.rig_view_embed.weight.shape) == (12, cfg.hidden_size)
        model.load_weights(dict(sd))
        torch.testing.assert_close(model.rig_view_embed.weight.cpu(), sd["rig_view_embed.weight"])
        # Every allow-listed tensor is logged with its reason.
        for key, reason in COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS.items():
            assert any(key in m and reason in m for m in infos), key

    @pytest.mark.cpu_only
    def test_allow_list_is_exactly_the_documented_set(self):
        assert set(COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS) == {
            "lm_head.weight",
            "norm.weight",
            "lidar_proj_in.weight",
            "lidar_proj_in.bias",
            "lidar_proj_out.weight",
            "lidar_proj_out.bias",
        }

    @pytest.mark.parametrize(
        "extra_key,match",
        [
            # Unknown top-level tensor.
            pytest.param(
                "some_new_head.weight",
                "unrecognized tensor.*some_new_head.weight",
                marks=pytest.mark.cpu_only,
            ),
            # Und-norm family, but not the allow-listed tensor.
            pytest.param("norm.bias", "unrecognized tensor.*norm.bias", marks=pytest.mark.cpu_only),
            # Skipped by the other recipes, not by this one.
            pytest.param(
                "action_pos_embed.weight",
                "unrecognized tensor.*action_pos_embed.weight",
                marks=pytest.mark.cpu_only,
            ),
            # Unmatched layer tensor.
            pytest.param(
                "layers.0.self_attn.new_proj.weight",
                "unrecognized tensor.*new_proj",
                marks=pytest.mark.cpu_only,
            ),
            # Mapped, but no constructed parameter takes it.
            pytest.param(
                "audio_proj_in.weight",
                "matched no constructed parameter.*audio2llm",
                marks=_NEEDS_CUDA,
            ),
            # Under a recognized Linear prefix, but not a tensor the Linear loader reads.
            pytest.param(
                "layers.0.self_attn.to_out.unexpected_tensor",
                "matched no constructed parameter.*to_out.0.unexpected_tensor",
                marks=_NEEDS_CUDA,
            ),
            # Under a source of a fused projection (to_q -> qkv_proj, gate_proj -> gate_up_proj).
            pytest.param(
                "layers.0.self_attn.to_q.extra",
                "matched no constructed parameter.*to_q.extra",
                marks=_NEEDS_CUDA,
            ),
            pytest.param(
                "layers.1.self_attn.add_k_proj.extra",
                "matched no constructed parameter.*cross_attention.to_k.extra",
                marks=_NEEDS_CUDA,
            ),
            pytest.param(
                "layers.0.mlp.gate_proj.weight_scale",
                "matched no constructed parameter.*gate_proj.weight_scale",
                marks=_NEEDS_CUDA,
            ),
            pytest.param(
                "layers.0.mlp_moe_gen.down_proj.extra",
                "matched no constructed parameter.*gen_layers.0.mlp.down_proj.extra",
                marks=_NEEDS_CUDA,
            ),
            pytest.param(
                "embed_tokens.extra",
                "matched no constructed parameter.*embed_tokens.extra",
                marks=_NEEDS_CUDA,
            ),
        ],
    )
    def test_unknown_key_raises(self, extra_key, match):
        sd = _multiview_state_dict(_reduced_multiview_config())
        sd[extra_key] = torch.ones(4)
        with pytest.raises(ValueError, match=match):
            self._model().load_weights(sd)

    @_NEEDS_CUDA
    @pytest.mark.parametrize(
        ("source", "mapped_leaf"),
        [
            # The generation tower's cross-attention K: one source of its fused QKV Linear.
            ("layers.0.self_attn.add_k_proj", "to_k"),
            ("layers.0.mlp.gate_proj", "gate_proj"),
        ],
        ids=["qkv-source", "gate-up-source"],
    )
    def test_fused_source_without_its_weight_raises(self, source, mapped_leaf):
        # The source still has a tensor under its prefix, so the fused Linear's per-source
        # weight dict is not empty; the missing weight is reported before the Linear loader.
        sd = _multiview_state_dict(_reduced_multiview_config())
        sd[f"{source}.extra"] = sd.pop(f"{source}.weight")
        missing = rf"is missing \['\S*{mapped_leaf}\.weight'\] for the Linear"
        with pytest.raises(ValueError, match=missing):
            self._model().load_weights(sd)

    @_NEEDS_CUDA
    def test_missing_rig_view_embed_raises(self):
        sd = _multiview_state_dict(_reduced_multiview_config())
        del sd["rig_view_embed.weight"]
        with pytest.raises(ValueError, match="rig_view_embed"):
            self._model().load_weights(sd)

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "source_key,alias_key,dest",
        [
            ("rig_view_embed.weight", "model.rig_view_embed.weight", "rig_view_embed.weight"),
            (
                "layers.0.self_attn.to_q.weight",
                "model.layers.0.self_attn.to_q.weight",
                "language_model.layers.0.self_attn.to_q.weight",
            ),
            ("proj_in.weight", "model.proj_in.weight", "vae2llm.weight"),
        ],
    )
    def test_destination_collision_raises(self, source_key, alias_key, dest):
        sd = _multiview_state_dict(_reduced_multiview_config())
        sd[alias_key] = sd[source_key].clone()
        with pytest.raises(ValueError, match=f"both map to '{re.escape(dest)}'") as excinfo:
            self._model().load_weights(sd)
        assert repr(source_key) in str(excinfo.value)
        assert repr(alias_key) in str(excinfo.value)

    @pytest.mark.parametrize(
        "key,make_bad,match",
        [
            # Broadcastable into the [12, H] table by Tensor.copy_.
            pytest.param(
                "rig_view_embed.weight",
                lambda t: t[:1].clone(),
                r"'rig_view_embed\.weight'.*shape \(1, 32\), expected \(12, 32\)",
                marks=_NEEDS_CUDA,
            ),
            # Broadcastable into a top-level [H] norm weight.
            pytest.param(
                "norm_moe_gen.weight",
                lambda t: t[:1].clone(),
                r"norm_moe_gen\.weight.*\(1,\)",
                marks=_NEEDS_CUDA,
            ),
            # Broadcastable into a per-layer [H] norm weight.
            pytest.param(
                "layers.1.input_layernorm_moe_gen.weight",
                lambda t: t[:1].clone(),
                r"input_layernorm_moe_gen\.weight.*\(1,\)",
                marks=_NEEDS_CUDA,
            ),
            # Linear weight: broadcastable [1, in] into [out, in].
            pytest.param(
                "layers.0.self_attn.to_out.weight",
                lambda t: t[:1].clone(),
                r"to_out\.weight.*shape \(1, 32\), expected \(32, 32\)",
                marks=_NEEDS_CUDA,
            ),
            # Linear weight with a non-broadcastable wrong shape.
            pytest.param(
                "layers.0.mlp_moe_gen.down_proj.weight",
                lambda t: torch.cat([t, t[:1]]),
                r"down_proj\.weight.*shape \(33, 64\), expected \(32, 64\)",
                marks=_NEEDS_CUDA,
            ),
            # Embedding (a Linear subclass) row broadcast.
            pytest.param(
                "embed_tokens.weight",
                lambda t: t[:1].clone(),
                r"embed_tokens\.weight.*shape \(1, 32\), expected \(64, 32\)",
                marks=pytest.mark.cpu_only,
            ),
            # Fused gate_up source.
            pytest.param(
                "layers.0.mlp.up_proj.weight",
                lambda t: t[:1].clone(),
                r"up_proj\.weight.*shape \(1, 32\), expected \(64, 32\)",
                marks=_NEEDS_CUDA,
            ),
        ],
    )
    def test_wrong_shape_raises(self, key, make_bad, match):
        sd = _multiview_state_dict(_reduced_multiview_config())
        sd[key] = make_bad(sd[key])
        with pytest.raises(ValueError, match=match):
            self._model().load_weights(sd)

    @_NEEDS_CUDA
    def test_fused_qkv_sources_are_checked_individually(self):
        """Per-source sizes that still sum to the fused width are rejected."""
        cfg = _reduced_multiview_config()
        sd = _multiview_state_dict(cfg)
        q = sd["layers.0.self_attn.add_q_proj.weight"]
        k = sd["layers.0.self_attn.add_k_proj.weight"]
        moved = cfg.head_dim
        sd["layers.0.self_attn.add_q_proj.weight"] = torch.cat([q, k[:moved]])
        sd["layers.0.self_attn.add_k_proj.weight"] = k[moved:].clone()
        with pytest.raises(ValueError, match=r"add_q_proj\.weight.*expected \(32, 32\)"):
            self._model().load_weights(sd)

    @pytest.mark.cpu_only
    def test_forward_refuses_until_multiview_attention_exists(self):
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        with pytest.raises(RuntimeError, match="attention policy"):
            model.forward(hidden_states=None, timestep=None, view_ids=torch.tensor([0]))

    @pytest.mark.cpu_only
    def test_forward_requires_view_ids(self):
        with pytest.raises(ValueError, match="view_ids"):
            self._model().forward(hidden_states=None, timestep=None)

    @pytest.mark.cpu_only
    def test_forward_refuses_no_camera(self):
        with pytest.raises(ValueError, match="at least one camera"):
            self._model().forward(
                hidden_states=None, timestep=None, view_ids=torch.zeros(0, dtype=torch.long)
            )


# ---------------------------------------------------------------------------
# CUDA-graph key
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestCudaGraphKey:
    """Inputs that change a multiview forward at equal tensor shapes change its graph key."""

    @staticmethod
    def _model_and_runner(cfg=None):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )

        model = Cosmos3VFMTransformer(_model_config(cfg or _reduced_multiview_config()))
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        model.register_cuda_graph_extra_key_fns(runner)
        return model, runner

    @classmethod
    def _runner(cls, cfg=None):
        return cls._model_and_runner(cfg)[1]

    @staticmethod
    def _inputs(view_ids=(1, 0, 5), caption_lens=(9, 6, 7), condition_frames=(0, 6, 12)):
        hidden = torch.zeros(1, 48, 18, 4, 6)
        text_mask = torch.zeros(3, 9, dtype=torch.long)
        for row, length in enumerate(caption_lens):
            text_mask[row, :length] = 1
        mask = torch.ones(1, 1, 18, 1, 1)
        mask[:, :, list(condition_frames)] = 0
        return dict(
            hidden_states=hidden,
            timestep=torch.tensor([0.993]),
            raw_timestep=torch.tensor([993]),
            text_ids=torch.ones(3, 9, dtype=torch.long),
            text_mask=text_mask,
            video_shape=(18, 4, 6),
            fps=30.0,
            noisy_frame_mask=mask,
            control_latents=torch.zeros_like(hidden),
            view_ids=torch.tensor(view_ids),
        )

    def test_equal_inputs_share_a_key(self):
        runner = self._runner()
        assert runner.get_graph_key(**self._inputs()) == runner.get_graph_key(**self._inputs())

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(dict(view_ids=(0, 1, 5)), id="camera_order"),
            pytest.param(dict(view_ids=(1, 0, 6)), id="camera_subset"),
            pytest.param(dict(caption_lens=(6, 9, 7)), id="caption_lens"),
            pytest.param(dict(condition_frames=(0,)), id="noisy_frames"),
        ],
    )
    def test_host_values_at_equal_shapes_change_the_key(self, change):
        runner = self._runner()
        base, changed = self._inputs(), self._inputs(**change)
        assert runner._get_tensor_shape_key(**base) == runner._get_tensor_shape_key(**changed)
        assert runner.get_graph_key(**base) != runner.get_graph_key(**changed)

    @pytest.mark.parametrize(
        "kwarg, value",
        [
            # fps sets the cross-view window of the attention plan.
            ("fps", 24.0),
            ("transfer_share_vision_temporal_positions", False),
        ],
    )
    def test_plan_and_layout_inputs_change_the_key(self, kwarg, value):
        runner = self._runner()
        base = self._inputs()
        changed = {**base, kwarg: value}
        assert runner.get_graph_key(**base) != runner.get_graph_key(**changed)

    @pytest.mark.parametrize("container", [list, tuple])
    def test_a_control_list_is_refused_under_the_runner(self, container):
        # The runner refreshes tensor arguments only: a list's contents would be replayed stale.
        runner = self._runner()
        base = self._inputs()
        controls = container([base["control_latents"]])
        with pytest.raises(TypeError, match="control_latents as one tensor"):
            runner.get_graph_key(**{**base, "control_latents": controls})

    def test_a_control_changes_the_key(self):
        runner = self._runner()
        base = self._inputs()
        without = {**base, "control_latents": None}
        assert dict(runner.get_graph_key(**base))["multiview_control_items"] == 1
        assert dict(runner.get_graph_key(**without))["multiview_control_items"] == 0

    def test_key_holds_the_host_values_the_capture_reads(self):
        key = dict(self._runner().get_graph_key(**self._inputs()))
        assert key["multiview_view_ids"] == (1, 0, 5)
        assert key["multiview_caption_lens"] == (9, 6, 7)
        assert key["multiview_noisy_frames"] == tuple(i not in (0, 6, 12) for i in range(18))
        assert key["multiview_control_items"] == 1

    @staticmethod
    def _host_inputs(view_ids=(1, 0, 5), caption_lens=(9, 6, 7), condition_frames=(0, 6, 12)):
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
            MultiviewHostInputs,
        )

        return MultiviewHostInputs(
            view_ids=view_ids,
            caption_lens=caption_lens,
            noisy_frames=tuple(i not in condition_frames for i in range(18)),
        )

    def test_host_inputs_key_like_the_tensors_they_copy(self):
        runner = self._runner()
        inputs = self._inputs()
        with_host = {**inputs, "multiview_host_inputs": self._host_inputs()}
        assert runner.get_graph_key(**with_host) == runner.get_graph_key(**inputs)

    def test_host_inputs_key_without_reading_the_tensors(self):
        # Meta tensors have shapes but no values: any read-back would raise.
        runner = self._runner()
        inputs = self._inputs()
        on_meta = {
            name: value.to("meta") if isinstance(value, torch.Tensor) else value
            for name, value in inputs.items()
        }
        with pytest.raises((NotImplementedError, RuntimeError)):
            runner.get_graph_key(**on_meta)
        host = self._host_inputs(caption_lens=(6, 9, 7), condition_frames=(0,))
        key = dict(runner.get_graph_key(**on_meta, multiview_host_inputs=host))
        assert key["multiview_view_ids"] == (1, 0, 5)
        assert key["multiview_caption_lens"] == (6, 9, 7)
        assert key["multiview_noisy_frames"] == (False,) + (True,) * 17

    def test_attention_policy_changes_the_key(self):
        import dataclasses

        model, runner = self._model_and_runner()
        policy = parse_multiview_attention_policy(_root_config(), model.multiview_rig)
        model.multiview_attention = policy
        inputs = self._inputs()
        key = runner.get_graph_key(**inputs)
        assert dict(key)["multiview_attention_policy"] == policy
        for change in (
            dict(cross_view_window_bounds=(-0.2, 0.0)),
            dict(control_attends_sensor=not policy.control_attends_sensor),
        ):
            model.multiview_attention = dataclasses.replace(policy, **change)
            assert runner.get_graph_key(**inputs) != key, change
        model.multiview_attention = policy
        assert runner.get_graph_key(**inputs) == key

    def test_graph_constants_are_recorded_and_released_by_key(self):
        model, _ = self._model_and_runner()
        builds = []

        def constant(key):
            return model._cuda_graph_constant(key, lambda: builds.append(key) or key)

        with model.record_cuda_graph_constants() as first:
            for key in ("a", "b", "a"):
                constant(key)
        with model.record_cuda_graph_constants() as second:
            for key in ("b", "c"):
                constant(key)
        assert first == {"a", "b"} and second == {"b", "c"}
        assert builds == ["a", "b", "c"]  # each built once
        model.release_cuda_graph_constants(keep=second)
        assert set(model._cuda_graph_constants) == {"b", "c"}
        model.release_cuda_graph_constants(keep=frozenset())
        assert model._cuda_graph_constants == {}
        # Outside a recording, a constant is still built and kept.
        constant("d")
        assert set(model._cuda_graph_constants) == {"d"}

    def test_multiview_runner_refuses_a_non_multiview_transformer(self):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        plain = Cosmos3VFMTransformer(
            _model_config(_reduced_multiview_config(backbone_type=None, multiview=None))
        )
        with pytest.raises(NotImplementedError, match="multiview checkpoints only"):
            Cosmos3MultiviewCUDAGraphRunner(
                CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=plain
            )

    def test_multiview_runner_evicts_only_after_a_successful_capture(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        runner.MAX_GRAPHS = 1

        def fake_capture(self, key, fn, args, kwargs):
            # Reads a constant of its own, as a warmup does, then fails or stores a graph.
            model._cuda_graph_constant(("constant", key), lambda: key)
            if key == "failing":
                raise ValueError("warmup failed")
            self.graphs[key] = SimpleNamespace(reset=lambda: None)

        monkeypatch.setattr(CUDAGraphRunner, "capture", fake_capture)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        runner.capture("a", lambda: None, (), {})
        assert set(runner.graphs) == {"a"}
        with pytest.raises(ValueError, match="warmup failed"):
            runner.capture("failing", lambda: None, (), {})
        # The failed capture kept the graph and its constant, and dropped its own constant.
        assert set(runner.graphs) == {"a"}
        assert set(model._cuda_graph_constants) == {("constant", "a")}
        runner.capture("b", lambda: None, (), {})
        assert set(runner.graphs) == {"b"}
        assert set(model._cuda_graph_constants) == {("constant", "b")}

    def test_multiview_runner_evicts_the_least_recently_used_graph(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        runner.MAX_GRAPHS = 2

        def fake_capture(self, key, fn, args, kwargs):
            # Every graph reads one shared constant and one of its own.
            model._cuda_graph_constant("shared", lambda: "shared")
            model._cuda_graph_constant(("own", key), lambda: key)
            self.graphs[key] = SimpleNamespace(reset=lambda: None)
            for per_key in (self.graph_outputs, self._graph_output_refs, self.static_inputs):
                per_key[key] = key

        monkeypatch.setattr(CUDAGraphRunner, "capture", fake_capture)
        monkeypatch.setattr(CUDAGraphRunner, "replay", lambda self, key, args, kwargs: (None,) * 4)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        runner.capture("a", lambda: None, (), {})
        runner.capture("b", lambda: None, (), {})
        # Replaying "a" leaves "b" as the least recently used graph.
        runner.replay("a", (), {})
        runner.capture("c", lambda: None, (), {})
        assert set(runner.graphs) == {"a", "c"}
        for per_key in (
            runner.graph_outputs,
            runner._graph_output_refs,
            runner.static_inputs,
            runner._graph_constant_keys,
        ):
            assert set(per_key) == {"a", "c"}
        assert list(runner._recent_keys) == ["a", "c"]
        # The shared constant stays with the graphs that still read it.
        assert set(model._cuda_graph_constants) == {"shared", ("own", "a"), ("own", "c")}

    def test_multiview_runner_resets_the_text_cache_before_every_call(self):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        model.register_cuda_graph_extra_key_fns(runner)
        runner.allow_capture = False
        seen = []

        def forward(**kwargs):
            seen.append((model.cached_kv, model.cached_multiview_plan))
            return "eager"

        graphed = runner.wrap(forward)
        stale = object()
        model.cached_kv, model.cached_multiview_plan = [stale], stale
        # An uncaptured key with capture disallowed runs eagerly, from an empty text cache.
        assert graphed(**self._inputs()) == "eager"
        assert seen == [(None, None)]
        assert graphed.__wrapped__ is forward

    def test_multiview_runner_clear_resets_the_text_cache(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        stale = object()

        def fake_capture(self, key, fn, args, kwargs):
            # A capture leaves its caption K/V and attention plan in the text cache.
            model.cached_kv, model.cached_multiview_plan = [stale], stale
            self.graphs[key] = SimpleNamespace(reset=lambda: None)

        monkeypatch.setattr(CUDAGraphRunner, "capture", fake_capture)
        runner.capture("a", lambda: None, (), {})
        assert set(runner.graphs) == {"a"} and model.cached_kv == [stale]
        runner.clear()
        assert runner.graphs == {}
        assert model.cached_kv is None and model.cached_multiview_plan is None

    @staticmethod
    def _graph_setup_pipeline(pipeline_cls, *, cuda_graph, offload_stages=()):
        pipeline = object.__new__(pipeline_cls)
        # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(
            cuda_graph=SimpleNamespace(enable=cuda_graph),
            torch_compile=SimpleNamespace(enable=False),
        )
        pipeline.offloader = SimpleNamespace(stages=lambda: offload_stages)
        pipeline._cuda_graph_runners = {}
        return pipeline

    def test_omni_pipeline_refuses_cuda_graphs_before_any_capture(self):
        pipeline = self._graph_setup_pipeline(Cosmos3OmniMoTPipeline, cuda_graph=True)
        pipeline.transformer = SimpleNamespace(forward=None)
        with pytest.raises(NotImplementedError, match="not supported by Cosmos3OmniMoTPipeline"):
            pipeline._setup_cuda_graphs()
        assert pipeline.transformer.forward is None and pipeline._cuda_graph_runners == {}
        # With offloading, the same refusal (not the base class's offloading one).
        offloading = self._graph_setup_pipeline(
            Cosmos3OmniMoTPipeline, cuda_graph=True, offload_stages=(("transformer",),)
        )
        with pytest.raises(NotImplementedError, match="not supported by Cosmos3OmniMoTPipeline"):
            offloading._setup_cuda_graphs()
        # Graphs disabled: nothing to refuse.
        self._graph_setup_pipeline(Cosmos3OmniMoTPipeline, cuda_graph=False)._setup_cuda_graphs()

    def test_multiview_pipeline_wraps_its_transformer_with_the_multiview_runner(self):
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        pipeline = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=True)
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        pipeline.transformer = model
        pipeline._setup_cuda_graphs()
        runner = pipeline._cuda_graph_runners["transformer"]
        assert isinstance(runner, Cosmos3MultiviewCUDAGraphRunner)
        assert model.forward.__wrapped__ == Cosmos3VFMTransformer.forward.__get__(model)
        assert "multiview_attention_policy" in runner._extra_key_fns
        offloading = self._graph_setup_pipeline(
            Cosmos3MultiviewPipeline, cuda_graph=True, offload_stages=(("transformer",),)
        )
        offloading.transformer = model
        with pytest.raises(NotImplementedError, match="not supported with visual generation"):
            offloading._setup_cuda_graphs()

    @pytest.mark.parametrize("module_type", ["Cosmos3CausalAttention", "Cosmos3CrossAttention"])
    def test_multiview_pipeline_refuses_cuda_graphs_with_flashinfer(self, module_type):
        # FlashInfer's batched-prefill plans are per CUDA stream, so a capture after the
        # runner's warmup would fail inside the first FlashInfer call; refuse at setup.
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        module = next(m for m in model.modules() if type(m).__name__ == module_type)
        module.attn_backend = "FLASHINFER"
        forward = model.forward
        pipeline = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=True)
        pipeline.transformer = model
        with pytest.raises(NotImplementedError, match="do not support the FLASHINFER") as error:
            pipeline._setup_cuda_graphs()
        assert "FA4 or CUDNN" in str(error.value)
        assert model.forward == forward and pipeline._cuda_graph_runners == {}
        # Graphs disabled: FLASHINFER runs eagerly.
        eager = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=False)
        eager.transformer = model
        eager._setup_cuda_graphs()
        assert eager._cuda_graph_runners == {}

    @pytest.mark.parametrize("ulysses_size", [1, 2])
    def test_multiview_pipeline_refuses_cuda_graphs_with_cfg_parallelism(self, ulysses_size):
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        forward = model.forward
        pipeline = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=True)
        # No process group: the mapping only carries the sizes.
        pipeline.pipeline_config.visual_gen_mapping = VisualGenMapping(
            world_size=2 * ulysses_size, rank=0, cfg_size=2, ulysses_size=ulysses_size
        )
        pipeline.transformer = model
        with pytest.raises(NotImplementedError, match=r"do not support CFG parallelism"):
            pipeline._setup_cuda_graphs()
        assert model.forward == forward and pipeline._cuda_graph_runners == {}
        # Graphs disabled: CFG parallelism runs eagerly.
        eager = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=False)
        eager.pipeline_config.visual_gen_mapping = SimpleNamespace(cfg_size=2, ulysses_size=1)
        eager.transformer = model
        eager._setup_cuda_graphs()
        assert eager._cuda_graph_runners == {}

    def test_multiview_pipeline_keeps_cuda_graphs_with_ulysses_only(self):
        model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
        pipeline = self._graph_setup_pipeline(Cosmos3MultiviewPipeline, cuda_graph=True)
        pipeline.pipeline_config.visual_gen_mapping = SimpleNamespace(cfg_size=1, ulysses_size=2)
        pipeline.transformer = model
        pipeline._setup_cuda_graphs()
        assert "transformer" in pipeline._cuda_graph_runners

    def test_non_multiview_checkpoint_keeps_its_key(self):
        runner = self._runner(_reduced_multiview_config(backbone_type=None, multiview=None))
        inputs = self._inputs()
        del inputs["view_ids"]
        key = runner.get_graph_key(**inputs)
        # Extra-key callback names are str; tensor-shape names wrap theirs in a ``.name``.
        extra_names = {name for name, _ in key if isinstance(name, str)}
        tensor_names = {name.name for name, _ in key if not isinstance(name, str)}
        assert tensor_names
        assert not any(name.startswith("multiview_") for name in extra_names | tensor_names)
        assert "transfer_share_vision_temporal_positions" not in extra_names | tensor_names


# ---------------------------------------------------------------------------
# Real checkpoint configs (no weights read)
# ---------------------------------------------------------------------------


def _read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _meta_checkpoint_tensors(transformer_dir: str) -> dict:
    """Every tensor of the real index as a ``meta`` tensor of its stored shape/dtype."""
    from safetensors import safe_open

    index = _read_json(
        os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors.index.json")
    )
    by_file: dict = {}
    for key, filename in index["weight_map"].items():
        by_file.setdefault(filename, []).append(key)
    tensors = {}
    for filename, keys in by_file.items():
        with safe_open(os.path.join(transformer_dir, filename), framework="pt") as f:
            for key in keys:
                tensor_slice = f.get_slice(key)
                dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[tensor_slice.get_dtype()]
                tensors[key] = torch.empty(tensor_slice.get_shape(), dtype=dtype, device="meta")
    return tensors


class TestRealCheckpointConfig:
    def test_real_configs_parse(self):
        checkpoint = _require_transfer_auto_checkpoint()
        transformer_config = _read_json(os.path.join(checkpoint, "transformer", "config.json"))
        assert transformer_config["backbone_type"] == COSMOS3_MULTIVIEW_BACKBONE_TYPE
        assert resolve_arch_recipe(SimpleNamespace(**transformer_config)) is MULTIVIEW_RECIPE

        rig = parse_multiview_rig_config(transformer_config["multiview"])
        assert len(rig.cameras) == 11
        assert rig.num_embeddings == 12
        assert rig.lidar_id == 11
        assert rig.cross_view_past_window_seconds == 0.4
        assert rig.camera_ids["camera_front_wide_120fov"] == 0
        assert rig.camera_ids["camera_cross_right_120fov"] == 1
        assert rig.camera_ids["camera_cross_left_120fov"] == 5
        assert sorted(rig.camera_ids.values()) == list(range(11))

        policy = load_multiview_attention_policy(checkpoint, rig)
        assert policy.joint_attn_implementation == "multiview"
        assert policy.backend == "maskless"
        assert policy.attention_scope == "decomposed"
        assert policy.geometry_position_encoding == "baseline"
        assert policy.cross_view_window_bounds == (-0.4, 0.0)
        assert policy.cross_view_window_includes_first_frame is False
        assert policy.control_attends_sensor is True
        assert policy.lidar_attends_captions is True
        assert policy.per_view_captions is True

    def test_real_vlm_config_sends_no_system_turn_without_controls(self):
        # The root vlm_config, not model_index.json's single-view default_use_system_prompt,
        # decides the system turn of captions without controls.
        checkpoint = _require_transfer_auto_checkpoint()
        assert _root_vlm_use_system_prompt(checkpoint) is False

    def test_real_shard_layout_passes_header_check(self):
        checkpoint = _require_transfer_auto_checkpoint()
        validate_safetensors_shard_layout(os.path.join(checkpoint, "transformer"))

    def test_model_index_dispatches_to_multiview_pipeline(self):
        checkpoint = _require_transfer_auto_checkpoint()
        assert AutoPipeline._detect_from_checkpoint(checkpoint) == "Cosmos3MultiviewPipeline"

    def test_synthetic_fixture_mirrors_real_key_families(self):
        checkpoint = _require_transfer_auto_checkpoint()
        index = _read_json(
            os.path.join(
                checkpoint, "transformer", "diffusion_pytorch_model.safetensors.index.json"
            )
        )
        real = {_key_family(k) for k in index["weight_map"]}
        synthetic = {_key_family(k) for k in _multiview_state_dict(_reduced_multiview_config())}
        assert real == synthetic

    def test_weight_statistics_table_matches_real_tensor_shapes(self):
        """Every real tensor belongs to a group of ``COSMOS3_TRANSFER_AUTO_WEIGHT_STATS``,
        every group has a real tensor, and each group's stored checkpoint shape is the shape
        of every real tensor of that group."""
        transformer_dir = os.path.join(_require_transfer_auto_checkpoint(), "transformer")
        real_shapes: dict = {}
        for key, tensor in _meta_checkpoint_tensors(transformer_dir).items():
            group = _key_family(key).replace("layers.N.", "layers.*.")
            assert group in COSMOS3_TRANSFER_AUTO_WEIGHT_STATS, key
            real_shapes.setdefault(group, set()).add(tuple(tensor.shape))
        assert set(real_shapes) == set(COSMOS3_TRANSFER_AUTO_WEIGHT_STATS)
        for group, (_, _, checkpoint_shape) in COSMOS3_TRANSFER_AUTO_WEIGHT_STATS.items():
            assert real_shapes[group] == {checkpoint_shape}, group

    def test_every_real_tensor_is_consumed_or_allow_listed(self, monkeypatch):
        """Meta-device transformer built from the real config; every tensor of the real
        index loads onto a parameter or is allow-listed, and every parameter is loaded."""
        import tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 as tf_module

        checkpoint = _require_transfer_auto_checkpoint()
        transformer_dir = os.path.join(checkpoint, "transformer")
        cfg = SimpleNamespace(**_read_json(os.path.join(transformer_dir, "config.json")))
        tensors = _meta_checkpoint_tensors(transformer_dir)
        assert len(tensors) == 809
        assert tuple(tensors["rig_view_embed.weight"].shape) == (12, 4096)

        infos = []
        monkeypatch.setattr(tf_module.logger, "info", infos.append)

        # Linear loading copies onto CUDA, which meta tensors cannot do; check the shapes
        # each Linear would receive instead. Everything else copies meta-to-meta.
        loaded_linears = []

        def check_linear_shapes(self, module, name, weight_dicts):
            rows = sum(d["weight"].shape[0] for d in weight_dicts)
            cols = {d["weight"].shape[1] for d in weight_dicts}
            assert (rows, *cols) == tuple(module.weight.shape), name
            loaded_linears.append(name)

        monkeypatch.setattr(
            tf_module.DynamicLinearWeightLoader, "load_linear_weights", check_linear_shapes
        )
        with torch.device("meta"):
            model = Cosmos3VFMTransformer(_model_config(cfg))
        assert tuple(model.rig_view_embed.weight.shape) == (12, 4096)
        policy = load_multiview_attention_policy(checkpoint, model.multiview_rig)
        model.multiview_attention = policy
        # Raises on any unmapped/unconsumed tensor and on any unloaded parameter.
        model.load_weights(dict(tensors))
        assert loaded_linears
        skipped = sorted(
            key for key in COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS if any(key in m for m in infos)
        )
        assert skipped == sorted(COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS)

        for extra_key, match in (
            ("unexpected_head.weight", "unexpected_head"),
            ("layers.0.self_attn.to_out.unexpected_tensor", "to_out.0.unexpected_tensor"),
            ("layers.0.self_attn.to_q.extra", "to_q.extra"),
        ):
            injected = copy.copy(tensors)
            injected[extra_key] = torch.empty(4, device="meta")
            with torch.device("meta"):
                model = Cosmos3VFMTransformer(_model_config(cfg))
            model.multiview_attention = policy
            with pytest.raises(ValueError, match=match):
                model.load_weights(injected)

        rig_shape = tuple(tensors["rig_view_embed.weight"].shape)
        q_shape = tuple(tensors["layers.0.self_attn.to_q.weight"].shape)
        for key, tensor, match in (
            # Aliases that collide with an existing tensor after "model." is stripped.
            (
                "model.rig_view_embed.weight",
                torch.empty(rig_shape, device="meta"),
                "both map to 'rig_view_embed.weight'",
            ),
            (
                "model.layers.0.self_attn.to_q.weight",
                torch.empty(q_shape, device="meta"),
                r"both map to 'language_model\.layers\.0\.self_attn\.to_q\.weight'",
            ),
            # Broadcastable wrong shape for the rig-view table.
            (
                "rig_view_embed.weight",
                torch.empty((1, rig_shape[1]), device="meta"),
                r"rig_view_embed\.weight.*shape \(1, 4096\), expected \(12, 4096\)",
            ),
        ):
            injected = copy.copy(tensors)
            injected[key] = tensor
            with torch.device("meta"):
                model = Cosmos3VFMTransformer(_model_config(cfg))
            model.multiview_attention = policy
            with pytest.raises(ValueError, match=match):
                model.load_weights(injected)
