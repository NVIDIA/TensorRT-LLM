# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose a Modeling V2 language model and its multimodal encoders."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.modeling_v2._features import step_targets
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.checkpoints.model_hooks import call_load_weights
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    EncoderGroup,
    MultimodalModelMixin,
    make_multimodal_encoder_model_config,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm.inputs.multimodal import select_multimodal_inputs
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
    from tensorrt_llm.inputs.multimodal import MultimodalParams

__all__ = ["MultimodalEncoderSpec", "MultimodalModelForCausalLM"]

# The loader and router read these flags from the composite class before construction.
_LANGUAGE_MODEL_CLASS_ATTRIBUTES = {
    "moe_impls_honored": frozenset(),
    "draft_moe_impls_honored": frozenset(),
    "supports_nvfp4_kv_cache": False,
    "resets_recurrent_state_in_context": False,
    "inforward_snapshot_min_main": 0,
    "inforward_snapshot_max_tail": 0,
}


@dataclass(frozen=True)
class MultimodalEncoderSpec:
    """A logical tower, its checkpoint key prefixes, and the modalities it encodes."""

    cls: type[nn.Module]
    weight_prefix: str | tuple[str, ...]
    modalities: tuple[str, ...]


class MultimodalModelForCausalLM(MultimodalModelMixin, nn.Module):
    """Compose ``llm_class`` with the towers declared in ``mm_encoder_specs``.

    Each tower packs compatible requests with ``build_batched_input``. Its forward
    returns [num_mm_tokens, hidden] in the same modality-major order. The mixin
    fuses these embeddings into the language model input.
    """

    llm_class: ClassVar[type[DecoderModelForCausalLM]]
    mm_encoder_specs: ClassVar[dict[str, MultimodalEncoderSpec]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        specs = cls.mm_encoder_specs
        prefixes = []
        modalities = set()
        for name, spec in specs.items():
            unknown_modalities = set(spec.modalities).difference(MEDIA_MODALITIES)
            if unknown_modalities:
                raise ValueError(
                    f"Encoder {name!r} declares unknown modalities {sorted(unknown_modalities)}"
                )
            if (
                not spec.modalities
                or modalities.intersection(spec.modalities)
                or len(set(spec.modalities)) != len(spec.modalities)
            ):
                raise ValueError("Each modality must belong to one multimodal encoder")
            modalities.update(spec.modalities)
            weights = (
                (spec.weight_prefix,) if isinstance(spec.weight_prefix, str) else spec.weight_prefix
            )
            if not weights or not all(weights):
                raise ValueError(f"Encoder {name!r} requires a nonempty weight prefix")
            prefixes.extend(weights)
            # nn.Module is not an ABC, and the shared encoder mixin also serves V1 towers
            # that do not need a batching hook. Check the concrete V2 tower at registration.
            tower = spec.cls
            if (
                not issubclass(tower, nn.Module)
                or inspect.isabstract(tower)
                or tower.forward is nn.Module.forward
                or any(
                    not callable(hook) or getattr(hook, "__isabstractmethod__", False)
                    for hook in (tower.forward, getattr(tower, "build_batched_input", None))
                )
            ):
                raise TypeError(f"Encoder {name!r} must implement build_batched_input and forward")
            if hasattr(tower, "get_mm_max_tokens_per_item") != hasattr(tower, "get_dummy_mm_data"):
                raise TypeError(
                    f"Encoder {name!r} must implement item sizing and dummy inputs together"
                )
        if any(
            left.startswith(right) or right.startswith(left)
            for left, right in combinations(prefixes, 2)
        ):
            raise ValueError("Multimodal encoder weight prefixes must not overlap")

        if not callable(cls._fuse_multimodal_embeddings) or getattr(
            cls._fuse_multimodal_embeddings, "__isabstractmethod__", False
        ):
            raise TypeError("A V2 model that fuses embeddings needs a concrete fusion hook")

        for flag in (
            "supports_encoder_cache",
            "supports_mm_encoder_item_scheduling",
            "supports_vision_gpu_normalize",
        ):
            if "mm_encoder_specs" not in cls.__dict__ and flag not in cls.__dict__:
                continue
            encoders = {
                name: bool(getattr(spec.cls, flag, False))
                for name, spec in specs.items()
                if flag != "supports_vision_gpu_normalize"
                or {"image", "video"}.intersection(spec.modalities)
            }
            supported = bool(encoders) and all(encoders.values())
            if cls.__dict__.get(flag) and not supported:
                supported_by = [name for name, available in encoders.items() if available]
                unsupported_by = [name for name, available in encoders.items() if not available]
                raise ValueError(
                    f"{flag} requires support from all participating encoders; "
                    f"supported by {supported_by}, unsupported by {unsupported_by}"
                )
            if flag not in cls.__dict__:
                setattr(cls, flag, supported)

        cls.supported_encoder_attention_backends = {
            name: getattr(spec.cls, "supported_encoder_attention_backends", frozenset())
            for name, spec in specs.items()
        }
        llm_class = cls.__dict__.get("llm_class")
        for name, default in _LANGUAGE_MODEL_CLASS_ATTRIBUTES.items():
            if llm_class is not None and name not in cls.__dict__:
                setattr(cls, name, getattr(llm_class, name, default))
        # The router checks engine features (`_features`) on the decoder's step targets.
        if llm_class is not None and "step_targets" not in cls.__dict__:
            cls.step_targets = step_targets(llm_class)

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: PretrainedConfig | None = None
    ) -> Literal["V1", "V2"] | None:
        return cls.llm_class.get_preferred_kv_cache_manager_version(pretrained_config)

    @classmethod
    def get_language_model_config(cls, pretrained_config: Any) -> Any:
        get_cfg = getattr(getattr(cls, "llm_class", None), "get_language_model_config", None)
        if get_cfg is not None:
            unwrapped = get_cfg(pretrained_config)
            if unwrapped is not None and unwrapped is not pretrained_config:
                return unwrapped
        return getattr(pretrained_config, "text_config", None) or pretrained_config

    @classmethod
    def get_num_mtp_layers(cls, pretrained_config: Any) -> int | None:
        get_layers = getattr(getattr(cls, "llm_class", None), "get_num_mtp_layers", None)
        if get_layers is None:
            return None
        return get_layers(cls.get_language_model_config(pretrained_config))

    @classmethod
    def get_mtp_hidden_size(cls, pretrained_config: Any) -> int | None:
        get_hidden = getattr(getattr(cls, "llm_class", None), "get_mtp_hidden_size", None)
        if get_hidden is None:
            return None
        return get_hidden(cls.get_language_model_config(pretrained_config))

    @classmethod
    def get_mamba_lora_projection_dims(cls, pretrained_config: Any) -> tuple[int, int] | None:
        get_dims = getattr(getattr(cls, "llm_class", None), "get_mamba_lora_projection_dims", None)
        if get_dims is None:
            return None
        return get_dims(cls.get_language_model_config(pretrained_config))

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the decoder and local encoders.

        Args:
            model_config: Engine-owned configuration. After tower construction it holds the
                decoder's text config and any per-layer KV cache specs set by the decoder.
        """
        super().__init__()
        composite = model_config.pretrained_config
        if not isinstance(composite, PretrainedConfig):
            raise ValueError("model_config.pretrained_config must be a PretrainedConfig")
        # The engine's own `ModelConfig`: the loader, the engine and KV sizing read it here.
        self.model_config = model_config
        # Built as the engine builds a decoder model (`skip_create_weights_in_init`), on its own
        # shallow copy, where it adopts the text config.
        self.llm = self.llm_class(model_config.copy_with(skip_create_weights_in_init=True))
        self.config = self.llm.config
        self.mm_encoders = nn.ModuleDict()
        groups = []
        if not model_config.disable_mm_encoder:
            active_specs = []
            for name, spec in self.mm_encoder_specs.items():
                if not hasattr(composite, f"{name}_config"):
                    raise ValueError(
                        f"{type(self).__name__} declares the {name!r} encoder, but the "
                        f"checkpoint config has no {name}_config"
                    )
                tower_config = getattr(composite, f"{name}_config")
                if tower_config is not None:
                    active_specs.append((name, spec, tower_config))
            # Publish the encoder parallel layout only when this rank builds a tower.
            # Non-encoder pipeline stages drop tower configs and must not register a layout
            # for item scheduling.
            if active_specs:
                encoder_model_config = (
                    make_multimodal_encoder_model_config(model_config)
                    if self.supports_mm_encoder_data_parallel
                    else model_config
                )
                layout = model_config._mm_encoder_parallel_layout
                for name, spec, tower_config in active_specs:
                    kwargs = {}
                    if self.supported_encoder_attention_backends[name]:
                        kwargs["model_config"] = (
                            encoder_model_config.copy_with().with_encoder_attention_backend(name)
                        )
                    elif layout is not None and layout.tp_size > 1:
                        model_config._mm_encoder_parallel_layout = None
                        raise ValueError(
                            f"{type(self).__name__} encoder {name!r} does not accept model_config "
                            "and cannot use encoder tensor parallelism "
                            f"(encoder_tp_size={layout.tp_size})."
                        )
                    tower = spec.cls(tower_config, self.llm.model_config.torch_dtype, **kwargs)
                    if (
                        isinstance(tower, MultimodalEncoderMixin)
                        and tower.encoder_cuda_graph_modality
                    ):
                        tower.configure_encoder_cuda_graph(model_config.multimodal_config)
                    self.mm_encoders[name] = tower
                    groups.append(EncoderGroup(spec.modalities, tower, tower.build_batched_input))
        self.mm_encoder_groups = tuple(groups)
        # Publish the decoder's KV geometry and text config after all towers have been built.
        layer_specs = self.llm.model_config.kv_cache_layer_specs
        if layer_specs is not None:
            model_config.set_kv_cache_layer_specs(layer_specs)
        model_config.pretrained_config = self.config

    @property
    def language_model(self) -> DecoderModelForCausalLM:
        return self.llm

    @property
    def text_embedding_layer(self) -> nn.Module:
        return self.llm.model.embed_tokens

    @property
    def dtype(self) -> torch.dtype:
        """The activation dtype. Set, not read off the first parameter, which may be a
        quantized one."""
        return self.model_config.torch_dtype

    # What the engine reads off the routed model is the language model's.

    @property
    def multimodal_token_ids(self) -> torch.Tensor | None:
        return getattr(self.llm, "multimodal_token_ids", None)

    @property
    def lm_head(self) -> nn.Module:
        return self.llm.lm_head

    @property
    def draft_config(self) -> ModelConfig | None:
        return self.llm.draft_config

    @property
    def draft_model(self) -> object | None:
        return self.llm.draft_model

    @property
    def spec_worker(self) -> SpecWorkerBase | None:
        return self.llm.spec_worker

    @property
    def samples_from_vocab_shards(self) -> bool:
        return bool(getattr(self.llm, "samples_from_vocab_shards", False))

    @property
    def spec_shard_max_bad_words(self) -> int | None:
        return getattr(self.llm, "spec_shard_max_bad_words", None)

    @property
    def runtime_hooks(self) -> Any:
        return getattr(self.llm, "runtime_hooks", None)

    @property
    def uses_mrope_deltas(self) -> bool:
        """The V2 decoder takes explicit M-RoPE positions and reads no per-slot deltas."""
        return False

    def apply_llm_torch_compile(self, *, backend, fullgraph: bool) -> None:
        """Compile only the language model's core; the tower stays eager."""
        self.llm.model = torch.compile(self.llm.model, backend=backend, fullgraph=fullgraph)

    @property
    def multimodal_data_device_paths(self) -> list[str] | None:
        """Use tower declarations even on workers without local encoders."""
        specs = self.mm_encoder_specs
        towers = self.mm_encoders or {name: spec.cls for name, spec in specs.items()}
        declarations = {
            name: getattr(tower, "multimodal_data_device_paths", None)
            for name, tower in towers.items()
        }
        if all(paths is None for paths in declarations.values()):
            return None
        return list(
            dict.fromkeys(
                path
                for name, paths in declarations.items()
                for path in (paths if paths is not None else specs[name].modalities)
            )
        )

    def select_multimodal_params(
        self, multimodal_params: Sequence[MultimodalParams], num_context_requests: int
    ) -> Sequence[MultimodalParams]:
        context_params = super().select_multimodal_params(multimodal_params, num_context_requests)
        return select_multimodal_inputs(context_params)

    def validate_request(self, request: LlmRequest) -> None:
        """Check the decoder vocabulary before the towers validate the prompt."""
        num_embeddings = self.llm.lm_head.num_embeddings
        token_bound = request.py_prompt_token_bound
        if token_bound is not None:
            if token_bound >= num_embeddings:
                raise ValueError("Token ID out of range")
        elif not request.check_token_id_range(num_embeddings):
            raise ValueError("Token ID out of range")
        if request.is_generation_only_request or self.model_config.disable_mm_encoder:
            return
        if request.py_multimodal_data:
            media = {m for m in MEDIA_MODALITIES if request.py_multimodal_data.get(m) is not None}
            for name in self.mm_encoders:
                media.difference_update(self.mm_encoder_specs[name].modalities)
            if media:
                raise ValueError(f"No local multimodal encoder supports {sorted(media)}")
        for tower in self.mm_encoders.values():
            validate = getattr(tower, "validate_request", None)
            if validate is not None:
                validate(request)

    def get_language_model_forward_kwargs(
        self, *, raw_input_ids: torch.Tensor | None, mm_inputs: PreparedLlmInputs, **kwargs: Any
    ) -> dict[str, Any]:
        """Pass engine arguments through to the V2 decoder and apply model-specific overrides."""
        prepared = super().get_language_model_forward_kwargs(
            raw_input_ids=raw_input_ids, mm_inputs=mm_inputs, **kwargs
        )
        # These two arguments describe the step to the multimodal hooks.
        kwargs.pop("multimodal_params", None)
        kwargs.pop("num_generation_requests", None)
        return {**kwargs, **prepared}

    def load_weights(self, weights, weight_mapper=None) -> None:
        """Route checkpoint keys by tower prefix, skipping values for disabled towers in this mapping."""
        encoder_keys = set()
        for name, spec in self.mm_encoder_specs.items():
            keys = [key for key in weights.keys() if key.startswith(spec.weight_prefix)]
            if name in self.mm_encoders:
                self.mm_encoders[name].load_weights({key: weights[key] for key in keys})
            if isinstance(weights, ConsumableWeightsDict):
                weights.mark_consumed_keys(keys)
            else:
                encoder_keys.update(keys)
        # Shard-aware decoders need the loader's checkpoint metadata and handles.
        if not isinstance(weights, ConsumableWeightsDict):
            weights = {key: weights[key] for key in weights.keys() if key not in encoder_keys}
        if (
            weight_mapper is not None
            and "weight_mapper" in inspect.getfullargspec(self.llm.load_weights).args
        ):
            weight_mapper.init_model_and_config(self.llm, self.llm.model_config)
        call_load_weights(self.llm.load_weights, weights, weight_mapper)
