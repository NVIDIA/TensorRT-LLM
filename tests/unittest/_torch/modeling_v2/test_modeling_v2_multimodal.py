# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Construction, weight ownership and forward behavior of a V2 multimodal model."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import KVCacheLayerSpec, ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _check_encoder_features
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin, use_mrope
from tensorrt_llm._torch.pyexecutor.engine.multimodal import (
    _validate_multimodal_input,
    maybe_bind_mrope_delta_cache,
    setup_mm_encoder_attn_metadata,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig, MultimodalEncoderCudaGraphConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

IMAGE_TOKEN = 7
PROMPT = torch.tensor([1, IMAGE_TOKEN, 2, IMAGE_TOKEN, 3], dtype=torch.int32)


class _TinyLlm(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        self.config = model_config.pretrained_config.text_config
        model_config.pretrained_config = self.config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding.from_pretrained(torch.arange(8.0)[:, None])
        self.lm_head = self.model.embed_tokens
        self.multimodal_token_ids = torch.tensor([IMAGE_TOKEN], dtype=torch.int32)

    def forward(self, **kwargs):
        return kwargs

    def load_weights(self, weights):
        self.loaded = weights


class _TinyTower(nn.Module):
    modality = "image"
    supports_encoder_cache = True

    def __init__(self, config, dtype):
        super().__init__()
        self.calls = 0

    def build_batched_input(self, params):
        return {"values": torch.cat([p.multimodal_data[self.modality]["values"] for p in params])}

    def forward(self, values):
        self.calls += 1
        return values

    def load_weights(self, weights):
        self.loaded = weights


class _TinyModel(MultimodalModelForCausalLM):
    llm_class = _TinyLlm
    mm_encoder_specs = {"vision": MultimodalEncoderSpec(_TinyTower, "model.visual.", ("image",))}


def _model(cls=_TinyModel, disable=False, text_dtype=torch.float32, **tower_configs):
    config = PretrainedConfig(
        text_config=PretrainedConfig(hidden_size=1, torch_dtype=text_dtype),
        # Each declared tower has a subconfig unless the caller overrides it.
        **({f"{name}_config": PretrainedConfig() for name in cls.mm_encoder_specs} | tower_configs),
    )
    return cls(
        ModelConfig(
            pretrained_config=config,
            disable_mm_encoder=disable,
            modeling_v2_target=cls,
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096),
        )
    )


def _params(*values):
    return MultimodalParams(
        multimodal_data={
            "image": {"values": torch.tensor(values, dtype=torch.float32)[:, None]},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0)],
                encoder_token_lengths=[len(values)],
                output_embedding_lengths=[len(values)],
            ),
        },
    )


def _forward(model, params, indices=(1, 3), **kwargs):
    return model(
        SimpleNamespace(num_contexts=1, num_generations=0),
        PROMPT,
        multimodal_params=[params],
        mm_token_indices=torch.tensor(indices),
        text_token_indices=torch.tensor([0, 2, 4]),
        **kwargs,
    )


@pytest.mark.parametrize("disable", [False, True], ids=["tower", "disable_mm_encoder"])
def test_construction_and_checkpoint_ownership(disable, monkeypatch):
    if disable:
        monkeypatch.setattr(_TinyTower, "__init__", lambda *args: pytest.fail("constructed tower"))

    class Checkpoint(ConsumableWeightsDict):
        def __getitem__(self, key):
            if disable and key.startswith("model.visual."):
                pytest.fail("read disabled tower weight")
            return super().__getitem__(key)

    model = _model(disable=disable)
    weights = Checkpoint({"model.visual.patch": 5, "model.layers.0.weight": 3})
    model.load_weights(weights)
    assert model.encoder_cache_active == (not disable)
    if disable:
        assert not model.mm_encoders
    else:
        assert model.mm_encoders["vision"].loaded == {"model.visual.patch": 5}
    assert model.llm.loaded is weights
    assert weights.keys() == ["model.layers.0.weight"]
    assert weights["model.layers.0.weight"] == 3
    assert weights.mark_consumed("model.layers.0") == 1


def test_embedding_dtype_uses_configured_activations() -> None:
    model = _model(text_dtype=torch.bfloat16)
    assert model.text_embedding_layer.weight.dtype == torch.float32
    assert model.embedding_dtype == torch.bfloat16


def test_mrope_decoder_binds_no_engine_delta_table() -> None:
    model = _model()
    model.config.rope_scaling = {"type": "mrope"}
    assert use_mrope(model) and not model.uses_mrope_deltas
    assert maybe_bind_mrope_delta_cache(model, 4) is None


def test_decoder_kv_layer_specs_reach_engine_config(monkeypatch: pytest.MonkeyPatch) -> None:
    specs = (
        KVCacheLayerSpec(head_dim=128, num_kv_heads=2, num_q_heads=8),
        KVCacheLayerSpec(head_dim=256, num_kv_heads=1, num_q_heads=8),
    )

    class Decoder(_TinyLlm):
        def __init__(self, model_config: ModelConfig) -> None:
            super().__init__(model_config)
            model_config.set_kv_cache_layer_specs(specs)

    monkeypatch.setattr(_TinyModel, "llm_class", Decoder)
    model = _model()
    assert model.model_config is not model.llm.model_config
    assert model.model_config.kv_cache_layer_specs == specs


@pytest.mark.parametrize("cached", [True, False], ids=["cached-bound", "scan-prompt"])
def test_prompt_token_bound_uses_decoder_vocabulary(cached: bool) -> None:
    model = _model()
    vocab_size = model.lm_head.num_embeddings
    for token, expected in (
        (vocab_size - 1, nullcontext()),
        (vocab_size, pytest.raises(ValueError, match="Token ID out of range")),
    ):
        request = LlmRequest(
            request_id=1,
            max_new_tokens=1,
            input_tokens=[token],
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        if cached:
            request.py_prompt_token_bound = token
        with expected:
            model.validate_request(request)


def test_composite_refuses_a_modality_without_a_local_tower() -> None:
    class OptionalAudio(_TinyModel):
        mm_encoder_specs = {
            **_TinyModel.mm_encoder_specs,
            "audio": MultimodalEncoderSpec(_TinyTower, "audio.", ("audio",)),
        }

    model = _model(OptionalAudio, audio_config=None)
    assert tuple(model.mm_encoders) == ("vision",)
    assert _forward(model, _params(8, 9))["inputs_embeds"].flatten().tolist() == [1, 8, 2, 9, 3]
    request = SimpleNamespace(
        py_prompt_token_bound=0,
        py_multimodal_data={"image": {}, "audio": {}},
        is_generation_only_request=False,
    )
    with pytest.raises(ValueError, match=r"No local multimodal encoder supports \['audio'\]"):
        model.validate_request(request)


def test_composite_requires_a_config_for_each_declared_tower() -> None:
    config = PretrainedConfig(text_config=PretrainedConfig(hidden_size=1))
    with pytest.raises(ValueError, match="declares the 'vision' encoder.*no vision_config"):
        _TinyModel(ModelConfig(pretrained_config=config, modeling_v2_target=_TinyModel))


def _encoder_parallel_config(
    cls,
    *,
    vision_config,
    encoder_data_parallel_size: int | None,
) -> ModelConfig:
    return ModelConfig(
        pretrained_config=PretrainedConfig(
            text_config=PretrainedConfig(hidden_size=1),
            vision_config=vision_config,
        ),
        mapping=Mapping(world_size=2, rank=0, tp_size=2),
        multimodal_config=MultimodalConfig(
            encoder_data_parallel_size=encoder_data_parallel_size,
        ),
        modeling_v2_target=cls,
    )


def test_encoder_parallel_layout_requires_a_local_tower() -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import _active_encoder_layout

    class EncoderDataParallel(_TinyModel):
        supports_mm_encoder_data_parallel = True

    config = _encoder_parallel_config(
        EncoderDataParallel,
        vision_config=None,
        encoder_data_parallel_size=2,
    )
    model = EncoderDataParallel(config)
    assert not model.mm_encoders
    assert config._mm_encoder_parallel_layout is None
    assert _active_encoder_layout(model) is None


def test_fixed_attention_encoder_rejects_encoder_tensor_parallelism() -> None:
    class FixedAttentionTower(_TinyTower):
        supported_encoder_attention_backends = frozenset()

    class FixedAttention(_TinyModel):
        supports_mm_encoder_data_parallel = True
        mm_encoder_specs = {
            "vision": MultimodalEncoderSpec(FixedAttentionTower, "model.visual.", ("image",))
        }

    assert FixedAttention.supported_encoder_attention_backends == {"vision": frozenset()}
    config = _encoder_parallel_config(
        FixedAttention,
        vision_config=PretrainedConfig(),
        encoder_data_parallel_size=1,
    )
    with pytest.raises(ValueError, match="encoder tensor parallelism"):
        FixedAttention(config)
    assert config._mm_encoder_parallel_layout is None


def test_language_model_tensor_parallelism_keeps_a_replicated_encoder() -> None:
    class EncoderDataParallel(_TinyModel):
        supports_mm_encoder_data_parallel = True

    config = _encoder_parallel_config(
        EncoderDataParallel,
        vision_config=PretrainedConfig(),
        encoder_data_parallel_size=None,
    )
    model = EncoderDataParallel(config)
    assert "vision" in model.mm_encoders
    assert config._mm_encoder_parallel_layout is None


@pytest.mark.parametrize("disable", [False, True], ids=["encoder", "disabled"])
def test_minimax_dep_admits_images_unless_the_encoder_is_disabled(disable):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.modeling import (
        ModelingV2MiniMaxM31FlashNvfp4Sm107Dep,
    )

    cls = ModelingV2MiniMaxM31FlashNvfp4Sm107Dep
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.model_config = ModelConfig(
        modeling_v2_target=cls,
        pretrained_config=PretrainedConfig(vision_config={}),
        disable_mm_encoder=disable,
    )
    with (
        pytest.raises(ValueError, match="no local multimodal encoder for image")
        if disable
        else nullcontext()
    ):
        _validate_multimodal_input(model, {"image": {}})


@pytest.mark.parametrize("disable", [False, True], ids=["local-tower", "disabled"])
def test_aggregated_composite_rejects_attached_embeddings(disable, monkeypatch):
    monkeypatch.setenv("TLLM_MULTIMODAL_DISAGGREGATED", "0")
    model = _model(disable=disable)
    data = {"multimodal_embedding": torch.ones(2, 1)}
    with pytest.raises(
        ValueError,
        match=r"^_TinyModel does not accept precomputed multimodal embeddings in this configuration$",
    ):
        _validate_multimodal_input(model, data)


def test_two_towers_restore_interleaved_prompt_order_across_requests():
    class Audio(_TinyTower):
        modality = "audio"

    class TwoTowers(_TinyModel):
        mm_encoder_specs = {
            **_TinyModel.mm_encoder_specs,
            "audio": MultimodalEncoderSpec(Audio, "audio.", ("audio",)),
        }

    model = _model(TwoTowers)
    for tower in model.mm_encoders.values():
        tower.model_config = ModelConfig()
    setup_mm_encoder_attn_metadata(model, nn.Identity(), 32, None, encoder_batch_size=4)
    for owner in (model, *model.mm_encoders.values()):
        assert owner.model_config.extra_attrs["encoder_max_num_tokens"] == 32
        assert owner.model_config.extra_attrs["encoder_batch_size"] == 4
    params = _params(30, 40, 50)
    params.multimodal_data["audio"] = {"values": torch.tensor([[10.0], [20.0], [60.0]])}
    params.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
        [("audio", 0), ("image", 0), ("audio", 1), ("image", 1)],
        encoder_token_lengths=[2, 2, 1, 1],
        output_embedding_lengths=[2, 2, 1, 1],
    )
    embeds = model.encode_multimodal_inputs([params, _params(70)])
    assert embeds[:, 0].tolist() == [10, 20, 30, 40, 60, 50, 70]
    assert model.mm_encoders["vision"].calls == 1
    assert model.mm_encoders["audio"].calls == 1


@pytest.mark.parametrize("configured", [None, 8], ids=["default-budget", "user-budget"])
def test_encoder_profile_covers_the_largest_tower_call(configured):
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    class LargeCallTower(_TinyTower):
        max_call_tokens = 32

        def get_mm_max_tokens_per_item(self, input_processor, max_num_encoder_tokens=None):
            return {"image": min(max_num_encoder_tokens, 64)}

        def get_dummy_mm_data(self, input_processor, *, max_num_encoder_tokens, mm_counts, dtype):
            return {"image": {"values": torch.zeros(max_num_encoder_tokens, 1)}}

    class LargeCall(_TinyModel):
        mm_encoder_specs = {
            "vision": MultimodalEncoderSpec(LargeCallTower, "model.visual.", ("image",))
        }

    creator = object.__new__(KvCacheCreator)
    # Without a user setting, the engine's budget is max_num_tokens.
    creator._model_engine = SimpleNamespace(
        model=_model(LargeCall),
        input_processor=None,
        encoder_max_num_tokens=8,
        encoder_batch_size=4,
    )
    creator._llm_args = SimpleNamespace(
        multimodal_config=MultimodalConfig(), encoder_max_num_tokens=configured
    )
    creator._profiling_stage_data = None
    (params,), token_cap, _ = creator._create_dummy_encoder_inputs()
    assert token_cap == len(params.multimodal_data["image"]["values"]) == (configured or 32)


def test_registration_requires_an_encoder_packing_hook():
    with pytest.raises(TypeError, match="build_batched_input"):

        class Incomplete(_TinyModel):
            mm_encoder_specs = {"vision": MultimodalEncoderSpec(nn.Identity, "vision.", ("image",))}


def test_registration_reports_towers_missing_a_requested_feature():
    class Audio(_TinyTower):
        supports_encoder_cache = False

    with pytest.raises(
        ValueError,
        match=r"supports_encoder_cache.*supported by \['vision'\], unsupported by \['audio'\]",
    ):

        class RequiresCache(_TinyModel):
            supports_encoder_cache = True
            mm_encoder_specs = {
                **_TinyModel.mm_encoder_specs,
                "audio": MultimodalEncoderSpec(Audio, "audio.", ("audio",)),
            }


def test_registration_rejects_an_unknown_modality():
    with pytest.raises(ValueError, match="images"):

        class MisspelledModality(_TinyModel):
            mm_encoder_specs = {"vision": MultimodalEncoderSpec(_TinyTower, "vision.", ("images",))}


def test_caller_and_multimodal_embeddings_conflict():
    with pytest.raises(ValueError, match="caller-supplied inputs_embeds"):
        _forward(_model(), _params(8, 9), inputs_embeds=torch.ones(len(PROMPT), 1))


def test_the_multimodal_token_count_must_match_the_placeholder_indices():
    with pytest.raises(ValueError, match="Multimodal token count mismatch"):
        _forward(_model(), _params(8, 9), indices=(1,))


def test_composite_forwards_vocab_shard_hooks_and_recurrent_class_flags():
    hooks = object()

    class _ShardedRecurrentLlm(_TinyLlm):
        resets_recurrent_state_in_context = True
        inforward_snapshot_min_main = 1
        inforward_snapshot_max_tail = 64

        def __init__(self, model_config):
            super().__init__(model_config)
            self._sharded = True
            self.runtime_hooks = hooks

        @property
        def samples_from_vocab_shards(self) -> bool:
            return self._sharded

    class _ShardedRecurrentModel(MultimodalModelForCausalLM):
        llm_class = _ShardedRecurrentLlm
        mm_encoder_specs = {
            "vision": MultimodalEncoderSpec(_TinyTower, "model.visual.", ("image",))
        }

    assert _TinyModel.resets_recurrent_state_in_context is False
    assert _TinyModel.inforward_snapshot_min_main == 0
    assert _TinyModel.inforward_snapshot_max_tail == 0

    assert _ShardedRecurrentModel.resets_recurrent_state_in_context is True
    assert _ShardedRecurrentModel.inforward_snapshot_min_main == 1
    assert _ShardedRecurrentModel.inforward_snapshot_max_tail == 64

    default_model = _model()
    assert default_model.samples_from_vocab_shards is False
    assert default_model.runtime_hooks is None

    model = _model(_ShardedRecurrentModel)
    assert model.samples_from_vocab_shards is True
    assert model.runtime_hooks is hooks
    model.llm._sharded = False
    assert model.samples_from_vocab_shards is False


def test_multimodal_forwards_model_declaration_hooks_to_llm_class() -> None:
    from tensorrt_llm._torch.models.modeling_utils import (
        resolve_language_model_config,
        resolve_mamba_lora_projection_dims,
        resolve_mtp_hidden_size,
        resolve_num_mtp_layers,
    )

    class _DeclaredLlm(nn.Module):
        @staticmethod
        def get_num_mtp_layers(pretrained_config: PretrainedConfig) -> int:
            return pretrained_config.num_nextn_predict_layers

        @staticmethod
        def get_mtp_hidden_size(pretrained_config: PretrainedConfig) -> int:
            return pretrained_config.hidden_size * 4

        @staticmethod
        def get_mamba_lora_projection_dims(
            pretrained_config: PretrainedConfig,
        ) -> tuple[int, int]:
            return (pretrained_config.hidden_size * 2, pretrained_config.hidden_size)

    class _DeclaredVlm(MultimodalModelForCausalLM):
        llm_class = _DeclaredLlm
        mm_encoder_specs = _TinyModel.mm_encoder_specs

    class _CustomConfigLlm(_DeclaredLlm):
        @staticmethod
        def get_language_model_config(pretrained_config: PretrainedConfig) -> PretrainedConfig:
            return getattr(pretrained_config, "llm_config", None) or pretrained_config

    class _CustomConfigVlm(MultimodalModelForCausalLM):
        llm_class = _CustomConfigLlm
        mm_encoder_specs = _TinyModel.mm_encoder_specs

    text_config = PretrainedConfig(hidden_size=64, num_nextn_predict_layers=1)
    llm_config = PretrainedConfig(hidden_size=32, num_nextn_predict_layers=2)
    composite = PretrainedConfig(text_config=text_config, llm_config=llm_config)

    assert resolve_language_model_config(composite, model_cls=_DeclaredVlm) is text_config
    assert resolve_num_mtp_layers(composite, model_cls=_DeclaredVlm) == 1
    assert resolve_num_mtp_layers(text_config, model_cls=_DeclaredVlm) == 1
    assert resolve_mtp_hidden_size(composite, model_cls=_DeclaredVlm) == 256
    assert resolve_mamba_lora_projection_dims(composite, model_cls=_DeclaredVlm) == (128, 64)

    assert resolve_language_model_config(composite, model_cls=_CustomConfigVlm) is llm_config
    assert resolve_num_mtp_layers(composite, model_cls=_CustomConfigVlm) == 2
    assert resolve_mtp_hidden_size(composite, model_cls=_CustomConfigVlm) == 128
    assert resolve_mamba_lora_projection_dims(composite, model_cls=_CustomConfigVlm) == (64, 32)

    assert resolve_num_mtp_layers(composite, model_cls=_TinyModel) is None
    assert resolve_mtp_hidden_size(composite, model_cls=_TinyModel) is None
    assert resolve_mamba_lora_projection_dims(composite, model_cls=_TinyModel) is None


@pytest.mark.parametrize(
    ("mm_config_kwargs", "match"),
    [
        pytest.param({"encoder_data_parallel_size": 2}, "encoder_data_parallel_size", id="dp"),
        pytest.param(
            {"encoder_cuda_graph": {"vision": MultimodalEncoderCudaGraphConfig(max_batch_size=1)}},
            "encoder_cuda_graph",
            id="cuda-graph",
        ),
        pytest.param({"vision_gpu_normalize": True}, "vision_gpu_normalize", id="gpu-normalize"),
        pytest.param(
            {"encoder_attention_backend": {"vision": "TRTLLM"}},
            "attention backend",
            id="attn-backend",
        ),
        pytest.param(
            {"encoder_side_stream_max_ahead": 1},
            "multimodal_data_device_paths",
            id="side-stream",
        ),
    ],
)
def test_router_checks_encoder_features_on_direct_multimodal_mixin_targets(mm_config_kwargs, match):
    class DirectMixinTarget(MultimodalModelMixin, nn.Module):
        supported_encoder_attention_backends = {"vision": frozenset()}

    config = ModelConfig(
        pretrained_config=PretrainedConfig(),
        multimodal_config=MultimodalConfig(**mm_config_kwargs),
    )
    with pytest.raises(NoTarget, match=match):
        _check_encoder_features(config, DirectMixinTarget)


@pytest.mark.parametrize(
    "mm_config_kwargs",
    [
        pytest.param(
            {
                "encoder_data_parallel_size": 2,
                "encoder_cuda_graph": {
                    "vision": MultimodalEncoderCudaGraphConfig(max_batch_size=1)
                },
                "vision_gpu_normalize": True,
                "encoder_attention_backend": {"vision": "TRTLLM"},
            },
            id="cuda-graph",
        ),
        pytest.param(
            {
                "encoder_data_parallel_size": 2,
                "encoder_side_stream_max_ahead": 1,
                "vision_gpu_normalize": True,
                "encoder_attention_backend": {"vision": "TRTLLM"},
            },
            id="side-stream",
        ),
    ],
)
def test_router_accepts_supported_encoder_features_on_direct_multimodal_mixin_targets(
    mm_config_kwargs,
):
    class DirectMixinTarget(MultimodalModelMixin, nn.Module):
        supports_mm_encoder_data_parallel = True
        encoder_cuda_graph_modality = "vision"
        supports_vision_gpu_normalize = True
        supported_encoder_attention_backends = {"vision": frozenset({"TRTLLM"})}

        @property
        def multimodal_data_device_paths(self):
            return ("image.pixel_values",)

    config = ModelConfig(
        pretrained_config=PretrainedConfig(),
        multimodal_config=MultimodalConfig(**mm_config_kwargs),
    )
    _check_encoder_features(config, DirectMixinTarget)


def test_only_declaring_towers_bind_encoder_graphs() -> None:
    class Vision(_TinyTower, MultimodalEncoderMixin):
        encoder_cuda_graph_modality = "vision"

    class Audio(_TinyTower, MultimodalEncoderMixin):
        modality = "audio"

    class Composite(_TinyModel):
        mm_encoder_specs = {
            "vision": MultimodalEncoderSpec(Vision, "visual.", ("image",)),
            "audio": MultimodalEncoderSpec(Audio, "audio.", ("audio",)),
        }

    graph = MultimodalEncoderCudaGraphConfig(max_batch_size=1)
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            text_config=PretrainedConfig(hidden_size=1, torch_dtype=torch.float32),
            vision_config=PretrainedConfig(),
            audio_config=PretrainedConfig(),
        ),
        multimodal_config=MultimodalConfig(encoder_cuda_graph={"vision": graph}),
    )
    _check_encoder_features(config, Composite)
    model = Composite(config)
    assert model.mm_encoders["vision"].encoder_cuda_graph_config == graph
    assert model.mm_encoders["audio"].encoder_cuda_graph_config is None
