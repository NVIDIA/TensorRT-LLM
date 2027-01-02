# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Internal VisualGen pipeline and model configuration helpers."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField

from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BatchingConfig,
    CacheBackendName,
    CacheConfig,
    CacheDiTConfig,
    CompilationConfig,
    CpuOffloadConfig,
    CudaGraphConfig,
    LinearQuantConfig,
    ParallelConfig,
    RuntimeLoRAConfig,
    SeaCacheConfig,
    TeaCacheConfig,
    TorchCompileConfig,
    VisualGenArgs,
)

# =============================================================================
# Utilities
# =============================================================================


def discover_pipeline_components(checkpoint_path: Path) -> Dict[str, Path]:
    """
    Discover components from a Diffusers pipeline manifest.

    Standard pipelines use ``model_index.json``. Experimental modular
    pipelines use ``modular_model_index.json`` but retain the same component
    subdirectory/config layout needed by TRT-LLM.

    Returns dict mapping component name to config.json path.
    """
    model_index_path = checkpoint_path / "model_index.json"
    if not model_index_path.exists():
        model_index_path = checkpoint_path / "modular_model_index.json"
    if not model_index_path.exists():
        return {}

    with open(model_index_path) as f:
        model_index = json.load(f)

    components = {}
    for key, value in model_index.items():
        if key.startswith("_") or value is None:
            continue
        config_path = checkpoint_path / key / "config.json"
        if config_path.exists():
            components[key] = config_path

    return components


def create_attention_metadata_state() -> Dict[str, Any]:
    """Create state shared by attention layers in one model component.

    The state outlives individual forwards and CUDA Graph captures. It owns the
    shape-keyed TRTLLM metadata cache, whose metadata objects also carry the FMHA
    plan caches, so one static block-sparse profile is planned once per component
    and shape instead of once per layer. Each model component receives a distinct
    state and must not execute concurrent forwards.
    """
    return {"metadata_cache": {}}


def clear_attention_metadata_state(state: Dict[str, Any]) -> None:
    """Clear all backend cache containers (dicts and sets) in an attention metadata state."""
    for key, val in state.items():
        if key == "bf16_attention_metadata_state" and isinstance(val, dict):
            clear_attention_metadata_state(val)
        elif isinstance(val, (dict, set)):
            val.clear()


def _model_config_value(value: Any, *, deep_copy: bool = True) -> Any:
    """Return a value for a per-component DiffusionModelConfig."""
    if value is None:
        return None
    if not deep_copy:
        return value
    if isinstance(value, BaseModel):
        return value.model_copy(deep=True)
    return deepcopy(value)


class _VisualGenConfigBase(BaseModel):
    """Base for internal VisualGen configs that carry runtime objects."""

    # Pydantic reserves `model_config` for class-level settings. This is not
    # a VisualGen model config; it lets fields hold objects such as Mapping.
    model_config = ConfigDict(arbitrary_types_allowed=True)


class DiffusionModelConfig(_VisualGenConfigBase):
    """Internal config for one TRT-LLM VisualGen model component."""

    component_name: Optional[str] = None
    pretrained_config: Optional[Any] = None
    mapping: Mapping = PydanticField(default_factory=Mapping)
    skip_create_weights_in_init: bool = False
    force_dynamic_quantization: bool = False
    allreduce_strategy: AllReduceStrategy = PydanticField(default=AllReduceStrategy.NCCL)
    extra_attrs: Dict = PydanticField(default_factory=dict)

    # Unified parallelism mapping copied from the owning pipeline config.
    visual_gen_mapping: Optional[Any] = None  # VisualGenMapping (lazy import)
    device: str = "cuda"

    dynamic_weight_quant: bool = False

    # Shared runtime configs copied from the owning pipeline config.
    quant_config: QuantConfig = PydanticField(default_factory=QuantConfig)
    # Per-layer quant (from load_diffusion_quant_config layer_quant_config; None until mixed-precision parsing exists)
    quant_config_dict: Optional[Dict[str, QuantConfig]] = None
    compilation: CompilationConfig = PydanticField(default_factory=CompilationConfig)
    torch_compile: TorchCompileConfig = PydanticField(default_factory=TorchCompileConfig)
    cuda_graph: CudaGraphConfig = PydanticField(default_factory=CudaGraphConfig)
    cpu_offload_config: CpuOffloadConfig = PydanticField(default_factory=CpuOffloadConfig)
    attention: AttentionConfig = PydanticField(default_factory=AttentionConfig)
    # Per-component metadata cache shared by VisualGen TRTLLM attention layers.
    attention_metadata_state: Optional[Dict[str, Any]] = None
    parallel: ParallelConfig = PydanticField(default_factory=ParallelConfig)
    cache: Optional[CacheConfig] = None

    # Observability — flat field mirrors VisualGenArgs.enable_layerwise_nvtx_marker.
    enable_layerwise_nvtx_marker: bool = False

    @property
    def cache_backend(self) -> Optional[CacheBackendName]:
        return self.cache.cache_backend if self.cache is not None else None  # type: ignore[return-value]

    @property
    def teacache(self) -> Optional[TeaCacheConfig]:
        return self.cache if isinstance(self.cache, TeaCacheConfig) else None

    @property
    def cache_dit(self) -> Optional[CacheDiTConfig]:
        return self.cache if isinstance(self.cache, CacheDiTConfig) else None

    @property
    def seacache(self) -> Optional[SeaCacheConfig]:
        return self.cache if isinstance(self.cache, SeaCacheConfig) else None

    @property
    def torch_dtype(self) -> "torch.dtype":
        """Get the torch dtype of the model (default: bfloat16)."""
        return torch.bfloat16

    def get_quant_config(self, name: Optional[str] = None) -> QuantConfig:
        """Get quantization config for a layer or global. Resembles LLM ModelConfig.get_quant_config."""
        if name is None or self.quant_config_dict is None:
            return self.quant_config
        if name in self.quant_config_dict:
            return self.quant_config_dict[name]
        return self.quant_config


# =============================================================================
# DiffusionPipelineConfig - Internal pipeline configuration (merged/parsed)
# =============================================================================


class DiffusionPipelineConfig(_VisualGenConfigBase):
    """Internal config for an entire VisualGen pipeline.

    This is created by PipelineLoader from VisualGenArgs + checkpoint and owns
    pipeline/runtime state plus one DiffusionModelConfig per model component.
    """

    model_configs: Dict[str, DiffusionModelConfig] = PydanticField(default_factory=dict)
    mapping: Mapping = PydanticField(default_factory=Mapping)
    skip_create_weights_in_init: bool = False
    force_dynamic_quantization: bool = False
    allreduce_strategy: AllReduceStrategy = PydanticField(default=AllReduceStrategy.NCCL)
    extra_attrs: Dict = PydanticField(default_factory=dict)

    # Unified parallelism mapping (populated by setup_visual_gen_mapping)
    visual_gen_mapping: Optional[Any] = None  # VisualGenMapping (lazy import)
    device: str = "cuda"

    dynamic_weight_quant: bool = False

    # Sub-configs from VisualGenArgs (merged during from_pretrained)
    quant_config: QuantConfig = PydanticField(default_factory=QuantConfig)
    # VAE quantization is component-scoped. None preserves checkpoint-driven
    # selection, while QuantConfig(quant_algo=None) explicitly disables it.
    vae_conv_quant_config: Optional[QuantConfig] = None
    # VAE Conv-only ModelOpt overrides. None lets the checkpoint determine the mode.
    vae_conv_dynamic_weight_quant: Optional[bool] = None
    vae_conv_dynamic_activation_quant: Optional[bool] = None
    # Per-layer quant (from load_diffusion_quant_config layer_quant_config; None until mixed-precision parsing exists)
    quant_config_dict: Optional[Dict[str, QuantConfig]] = None
    compilation: CompilationConfig = PydanticField(default_factory=CompilationConfig)
    torch_compile: TorchCompileConfig = PydanticField(default_factory=TorchCompileConfig)
    cuda_graph: CudaGraphConfig = PydanticField(default_factory=CudaGraphConfig)
    batching: BatchingConfig = PydanticField(default_factory=BatchingConfig)
    cpu_offload_config: CpuOffloadConfig = PydanticField(default_factory=CpuOffloadConfig)
    attention: AttentionConfig = PydanticField(default_factory=AttentionConfig)
    # Seed state copied into each model component before attention metadata is created.
    attention_metadata_state: Optional[Dict[str, Any]] = None
    parallel: ParallelConfig = PydanticField(default_factory=ParallelConfig)
    cache: Optional[CacheConfig] = None
    runtime_lora: Optional[RuntimeLoRAConfig] = None

    # Observability — flat field mirrors VisualGenArgs.enable_layerwise_nvtx_marker.
    enable_layerwise_nvtx_marker: bool = False

    @property
    def primary_model_config(self) -> DiffusionModelConfig:
        return self.model_configs["transformer"]

    @property
    def primary_pretrained_config(self) -> Any:
        return self.primary_model_config.pretrained_config

    @property
    def cache_backend(self) -> Optional[CacheBackendName]:
        return self.cache.cache_backend if self.cache is not None else None  # type: ignore[return-value]

    @property
    def teacache(self) -> Optional[TeaCacheConfig]:
        return self.cache if isinstance(self.cache, TeaCacheConfig) else None

    @property
    def cache_dit(self) -> Optional[CacheDiTConfig]:
        return self.cache if isinstance(self.cache, CacheDiTConfig) else None

    @property
    def seacache(self) -> Optional[SeaCacheConfig]:
        return self.cache if isinstance(self.cache, SeaCacheConfig) else None

    @property
    def torch_dtype(self) -> "torch.dtype":
        """Get the torch dtype of the model (default: bfloat16)."""
        return torch.bfloat16

    def get_quant_config(self, name: Optional[str] = None) -> QuantConfig:
        """Get quantization config for a layer or global. Resembles LLM ModelConfig.get_quant_config."""
        if name is None or self.quant_config_dict is None:
            return self.quant_config
        if name in self.quant_config_dict:
            return self.quant_config_dict[name]
        return self.quant_config

    def _make_model_config(
        self,
        component_name: str,
        model_pretrained_config: Any,
        quant: tuple[QuantConfig, dict | None, bool, bool] | None = None,
    ) -> DiffusionModelConfig:
        """Build a component config, falling back to pipeline quantization when unspecified."""
        if quant is None:
            quant = (
                self.quant_config,
                self.quant_config_dict,
                self.dynamic_weight_quant,
                self.force_dynamic_quantization,
            )
        quant_config, quant_config_dict, dynamic_weight_quant, force_dynamic_quantization = quant
        return DiffusionModelConfig(
            component_name=_model_config_value(component_name),
            pretrained_config=_model_config_value(model_pretrained_config),
            # Topology mappings carry distributed process-group handles.
            mapping=_model_config_value(self.mapping, deep_copy=False),
            skip_create_weights_in_init=_model_config_value(self.skip_create_weights_in_init),
            force_dynamic_quantization=_model_config_value(force_dynamic_quantization),
            allreduce_strategy=_model_config_value(self.allreduce_strategy),
            extra_attrs=_model_config_value(self.extra_attrs),
            # Topology mappings carry distributed process-group handles.
            visual_gen_mapping=_model_config_value(self.visual_gen_mapping, deep_copy=False),
            device=_model_config_value(self.device),
            dynamic_weight_quant=_model_config_value(dynamic_weight_quant),
            quant_config=_model_config_value(quant_config),
            quant_config_dict=_model_config_value(quant_config_dict),
            compilation=_model_config_value(self.compilation),
            torch_compile=_model_config_value(self.torch_compile),
            cuda_graph=_model_config_value(self.cuda_graph),
            cpu_offload_config=_model_config_value(self.cpu_offload_config),
            attention=_model_config_value(self.attention),
            attention_metadata_state=_model_config_value(self.attention_metadata_state),
            parallel=_model_config_value(self.parallel),
            cache=_model_config_value(self.cache),
            enable_layerwise_nvtx_marker=_model_config_value(self.enable_layerwise_nvtx_marker),
        )

    @classmethod
    def _resolve_quant_config(
        cls,
        user_quant: dict | QuantConfig | None,
        checkpoint_quant: dict | None,
    ) -> tuple[QuantConfig, dict | None, bool, bool]:
        """Prefer an explicit user algorithm over each component's checkpoint metadata.

        User configs without a non-None quant_algo fall back to the checkpoint.
        """
        if isinstance(user_quant, dict) and user_quant.get("quant_algo") is not None:
            return cls.load_diffusion_quant_config(user_quant)
        if isinstance(user_quant, QuantConfig) and user_quant.quant_algo is not None:
            ignore_steps = (
                user_quant.ignore_steps if isinstance(user_quant, LinearQuantConfig) else []
            )
            # Keep the validated typed fields and resolve loading modes through the shared parser.
            _, layer_quant_config, dynamic_weights, dynamic_activations = (
                cls.load_diffusion_quant_config(
                    {
                        "quant_algo": user_quant.quant_algo,
                        "dynamic": bool(ignore_steps),
                        "ignore_steps": ignore_steps,
                    }
                )
            )
            return user_quant, layer_quant_config, dynamic_weights, dynamic_activations
        if isinstance(checkpoint_quant, dict):
            return cls.load_diffusion_quant_config(checkpoint_quant)
        return QuantConfig(), None, False, False

    @staticmethod
    def load_diffusion_quant_config(
        quant_config_dict: dict,
    ) -> Tuple[QuantConfig, Optional[Dict], bool, bool]:
        """
        Parse quantization config in ModelOpt format.

        Returns: (quant_config, layer_quant_config, dynamic_weight_quant, dynamic_activation_quant)
            - quant_config: Global QuantConfig
            - layer_quant_config: Per-layer config dict (None if not using mixed precision)
            - dynamic_weight_quant: Whether to quantize weights at load time
            - dynamic_activation_quant: Whether to quantize activations dynamically
        """
        quant_algo_str = quant_config_dict.get("quant_algo")
        quant_algo = None
        if isinstance(quant_algo_str, QuantAlgo):
            quant_algo = quant_algo_str
        elif quant_algo_str:
            algo_map = {
                "FP8": QuantAlgo.FP8,
                "FP8_BLOCK_SCALES": QuantAlgo.FP8_BLOCK_SCALES,
                "FP8_PER_CHANNEL_PER_TOKEN": QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN,
                "NVFP4": QuantAlgo.NVFP4,
                "W4A16_AWQ": QuantAlgo.W4A16_AWQ,
                "W4A8_AWQ": QuantAlgo.W4A8_AWQ,
                "W8A8_SQ_PER_CHANNEL": QuantAlgo.W8A8_SQ_PER_CHANNEL,
            }
            quant_algo = algo_map.get(quant_algo_str)
            if quant_algo is None:
                raise ValueError(f"Unknown quant_algo: {quant_algo_str}")

        # Parse group_size and dynamic flags from config_groups
        group_size = None
        dynamic_weight_quant = False
        dynamic_activation_quant = False
        for group_config in quant_config_dict.get("config_groups", {}).values():
            weights_config = group_config.get("weights", {})
            activations_config = group_config.get("input_activations", {})
            dynamic_weight_quant = weights_config.get("dynamic", False)
            dynamic_activation_quant = activations_config.get("dynamic", False)
            # Extract group_size from weights config (e.g., NVFP4: group_size=16)
            if group_size is None:
                group_size = weights_config.get("group_size")
            break

        # FP8_PER_CHANNEL_PER_TOKEN quantizes activations per-token at runtime;
        # static activation quantization is not currently supported.
        if quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN:
            dynamic_activation_quant = True

        # Set defaults based on quant_algo if group_size not specified
        if group_size is None:
            if quant_algo in (QuantAlgo.NVFP4,):
                group_size = 16  # NVFP4 default
            elif quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
                group_size = 128  # FP8 blockwise default

        # Auto-enable dynamic weight quantization if quant_algo is specified
        # but no explicit config_groups setting is present.
        # This allows simple configs like {"quant_algo": "FP8"} to work.
        if quant_algo is not None and not quant_config_dict.get("config_groups"):
            dynamic_weight_quant = quant_config_dict.get("dynamic", True)
            # NVFP4 requires dynamic activation quantization when using dynamic mode
            # since input_scale is not calibrated
            if quant_algo == QuantAlgo.NVFP4 and dynamic_weight_quant:
                dynamic_activation_quant = True
            if quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN:
                dynamic_activation_quant = True

        quant_config = LinearQuantConfig(
            quant_algo=quant_algo,
            group_size=group_size,
            exclude_modules=quant_config_dict.get("ignore"),
            ignore_steps=quant_config_dict.get("ignore_steps", []),
        )

        if quant_config.ignore_steps and not dynamic_weight_quant:
            raise ValueError(
                "quant_config.ignore_steps requires a quant_algo and dynamic weight "
                "quantization from a BF16/FP16 checkpoint (dynamic: true)."
            )

        # TODO: Per-layer config (None for now - future: parse mixed precision settings)
        layer_quant_config = None

        return quant_config, layer_quant_config, dynamic_weight_quant, dynamic_activation_quant

    @staticmethod
    def load_vae_conv_quant_config(
        quant_config_dict: dict,
        checkpoint_quant_config_dict: Optional[dict] = None,
    ) -> Tuple[QuantConfig, Optional[bool], Optional[bool]]:
        """Overlay VAE quantization on its checkpoint and parse dynamic modes.

        A top-level ``dynamic`` is shorthand for setting both weight and
        activation quantization. Alternatively, one ModelOpt config group may
        set ``weights.dynamic`` and ``input_activations.dynamic`` independently.
        Omitted values remain ``None`` so the VAE loader can resolve them from
        checkpoint contents. A user dictionary without ``quant_algo`` inherits
        the VAE checkpoint algorithm; an explicit ``QuantConfig`` is handled by
        the caller and can disable checkpoint-driven quantization.
        """
        has_shorthand = "dynamic" in quant_config_dict
        has_groups = "config_groups" in quant_config_dict
        if has_shorthand and has_groups:
            raise ValueError(
                "vae_config.quant_conv_config cannot specify both top-level 'dynamic' and "
                "'config_groups' dynamic settings"
            )

        dynamic_weight: Optional[bool] = None
        dynamic_activation: Optional[bool] = None

        if has_shorthand:
            dynamic = quant_config_dict["dynamic"]
            if type(dynamic) is not bool:
                raise ValueError("vae_config.quant_conv_config 'dynamic' must be a boolean")
            dynamic_weight = dynamic_activation = dynamic
        elif has_groups:
            config_groups = quant_config_dict["config_groups"]
            if not isinstance(config_groups, dict) or len(config_groups) != 1:
                raise ValueError(
                    "vae_config.quant_conv_config supports exactly one ModelOpt config group"
                )
            group_name, group_config = next(iter(config_groups.items()))
            if not isinstance(group_config, dict):
                raise ValueError(
                    f"vae_config.quant_conv_config group {group_name!r} must contain a dictionary"
                )

            def _dynamic_value(section_name: str) -> Optional[bool]:
                section = group_config.get(section_name, {})
                if not isinstance(section, dict):
                    raise ValueError(
                        f"vae_config.quant_conv_config group {group_name!r} section "
                        f"{section_name!r} must contain a dictionary"
                    )
                if "dynamic" not in section:
                    return None
                value = section["dynamic"]
                if type(value) is not bool:
                    raise ValueError(
                        f"vae_config.quant_conv_config {section_name}.dynamic must be a boolean"
                    )
                return value

            dynamic_weight = _dynamic_value("weights")
            dynamic_activation = _dynamic_value("input_activations")

        effective_quant_config = dict(quant_config_dict)
        if effective_quant_config.get("quant_algo") is None and isinstance(
            checkpoint_quant_config_dict, dict
        ):
            effective_quant_config["quant_algo"] = checkpoint_quant_config_dict.get("quant_algo")
        quant_config, _, _, _ = DiffusionPipelineConfig.load_diffusion_quant_config(
            effective_quant_config
        )
        if (
            dynamic_weight is not None or dynamic_activation is not None
        ) and quant_config.quant_algo != QuantAlgo.NVFP4:
            raise ValueError("VAE dynamic quantization settings require quant_algo='NVFP4'")

        return quant_config, dynamic_weight, dynamic_activation

    @staticmethod
    def _convert_quantization_metadata(
        qmeta: Dict,
        tensor_keys: List[str],
    ) -> Dict:
        """
        TODO: Consider refactor this to be a utility functions.
        Convert per-layer ``_quantization_metadata`` to ModelOpt format.

        Some checkpoints (e.g. HuggingFace-quantized FP8) embed per-layer
        quantization info as::

            {"format_version": "1.0",
             "layers": {"model.diffusion_model.block.attn.to_q": {"format": "float8_e4m3fn"}, ...}}

        This converts it to the ModelOpt-compatible dict that
        :meth:`load_diffusion_quant_config` understands::

            {"quant_algo": "FP8",
             "config_groups": {"default": {"weights": {"dynamic": false}, ...}},
             "ignore": ["proj_in", "proj_out", ...]}
        """
        _FORMAT_TO_ALGO = {
            "float8_e4m3fn": "FP8",
        }

        layers = qmeta.get("layers", {})
        if not layers:
            return {}

        formats = {info.get("format") for info in layers.values()}
        if len(formats) != 1:
            logger.warning(f"_quantization_metadata has mixed formats {formats}; skipping")
            return {}

        fmt = formats.pop()
        quant_algo = _FORMAT_TO_ALGO.get(fmt)
        if quant_algo is None:
            logger.warning(f"_quantization_metadata format '{fmt}' is not supported; skipping")
            return {}

        quantized_layers = set(layers.keys())

        # Build ignore list: weight-bearing layers NOT in the quantized set.
        # Tensor keys ending with ".weight" (but not ".weight_scale") indicate
        # layers that own learnable weights.
        non_quantized = []
        for key in tensor_keys:
            if key.endswith(".weight") and not key.endswith("_scale.weight"):
                layer_name = key[: -len(".weight")]
                if layer_name not in quantized_layers:
                    non_quantized.append(layer_name)

        result = {
            "quant_algo": quant_algo,
            "config_groups": {
                "default": {
                    "weights": {"dynamic": False},
                    "input_activations": {"dynamic": False},
                }
            },
            "ignore": sorted(non_quantized),
        }
        logger.info(
            f"Converted _quantization_metadata: algo={quant_algo}, "
            f"{len(quantized_layers)} quantized layers, "
            f"{len(non_quantized)} excluded layers"
        )
        return result

    @classmethod
    def _try_load_safetensors_config(
        cls, checkpoint_path: Path, *, detect_pipeline: bool = False
    ) -> Optional[Dict]:
        """Read a native checkpoint. Skip auxiliary files when scanning a directory.

        Args:
            checkpoint_path: Checkpoint directory or explicit safetensors file.
            detect_pipeline: Require native LTX metadata and skip quantization parsing.
        """
        try:
            import safetensors.torch
            from safetensors import SafetensorError
        except ImportError:
            return None

        explicit = checkpoint_path.is_file() and checkpoint_path.suffix == ".safetensors"
        candidates = (
            [checkpoint_path] if explicit else sorted(checkpoint_path.glob("*.safetensors"))
        )
        for path in candidates:
            try:
                with safetensors.torch.safe_open(str(path), framework="pt") as f:
                    meta = f.metadata()
                    if not meta or "config" not in meta:
                        continue
                    config = json.loads(meta["config"])
                    if not isinstance(config, dict):
                        continue
                    if (detect_pipeline or not explicit) and not (
                        isinstance(config.get("transformer"), dict)
                        and any(isinstance(config.get(key), dict) for key in ("vae", "audio_vae"))
                    ):
                        continue
                    if detect_pipeline:
                        return config
                    keys = list(f.keys()) if "_quantization_metadata" in meta else []
            except (OSError, SafetensorError, json.JSONDecodeError):
                continue

            try:
                if "quantization_config" in meta:
                    config["quantization_config"] = json.loads(meta["quantization_config"])
                elif "_quantization_metadata" in meta:
                    qmeta = json.loads(meta["_quantization_metadata"])
                    if not isinstance(qmeta, dict) or not isinstance(qmeta.get("layers", {}), dict):
                        return None
                    converted = cls._convert_quantization_metadata(qmeta, keys)
                    if converted:
                        config["quantization_config"] = converted
            except json.JSONDecodeError:
                # A corrupt quantization record must not select a different model.
                return None
            return config
        return None

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str,
        args: Optional["VisualGenArgs"] = None,
        **kwargs: Any,
    ) -> "DiffusionPipelineConfig":
        """
        Load config from pretrained checkpoint.

        Called by PipelineLoader with VisualGenArgs:
            config = DiffusionPipelineConfig.from_pretrained(
                checkpoint_dir=args.model,
                args=args,
            )

        Supported checkpoint layouts:
        * **Diffusers directory layout** -- ``model_index.json`` or
          ``modular_model_index.json`` with component sub-directories each
          containing ``config.json``.
        * **Single-safetensors** -- no ``model_index.json``; config embedded
          in the safetensors metadata header under a ``"config"`` key.  The
          transformer section is extracted as ``pretrained_config`` and the
          full dict is stored in ``extra_attrs["monolithic_safetensors_config"]``
          for use by component configurators.
        * **Native LongLive 2.0** -- directory with the ``model_bf16.pt`` generator.

        Args:
            checkpoint_dir: Path to checkpoint
            args: VisualGenArgs containing user config
                - (compilation_config, torch_compile_config, cuda_graph_config,
                   cpu_offload_config, pipeline_config, attention_config, parallel_config,
                   cache_config)
            **kwargs: Additional config options (e.g., mapping)
        """
        kwargs.pop("trust_remote_code", None)

        # Extract sub-configs from args or use defaults.
        compilation_cfg = args.compilation_config if args else CompilationConfig()
        torch_compile_cfg = args.torch_compile_config if args else TorchCompileConfig()
        cuda_graph_cfg = args.cuda_graph_config if args else CudaGraphConfig()
        batching_cfg = args.batching_config if args else BatchingConfig()
        offload_cfg = args.cpu_offload_config if args else CpuOffloadConfig()
        attention_cfg = args.attention_config if args else AttentionConfig()
        parallel_cfg = args.parallel_config if args else ParallelConfig()
        cache_cfg = args.cache_config if args else None
        runtime_lora_cfg = args.runtime_lora_config if args else None
        enable_layerwise_nvtx_marker = bool(args.enable_layerwise_nvtx_marker) if args else False

        from .modeling_v2.models.longlive.checkpoint import is_longlive2_checkpoint
        from .pipeline_registry import PipelineComponent

        component = PipelineComponent.TRANSFORMER
        checkpoint_path = Path(checkpoint_dir)
        extra_attrs: Dict[str, Any] = {}

        # Preserve all registry-resolved model options, including False and None.
        # Direct callers may supply the raw dictionary without a PipelineLoader.
        resolved_pipeline_config = kwargs.pop("pipeline_config", None)
        if resolved_pipeline_config is None:
            resolved_pipeline_config = dict(args.pipeline_config) if args else {}
        extra_attrs.update(resolved_pipeline_config)

        model_index_path = checkpoint_path / "model_index.json"
        if not model_index_path.exists():
            model_index_path = checkpoint_path / "modular_model_index.json"
        model_index = {}
        if model_index_path.exists():
            with open(model_index_path) as f:
                model_index = json.load(f)

        family = model_index.get("_class_name")
        h3_workflow = None
        if family == "MiniMaxH3ModularPipeline" or (
            family is None
            and model_index.get("transformer") == ["diffusers", "MiniMaxH3Transformer3DModel"]
        ):
            h3_workflow = resolved_pipeline_config.get("workflow")
        if h3_workflow is not None:
            if h3_workflow not in ("fl2va", "ref2va"):
                raise ValueError("MiniMax-H3 workflow must be 'fl2va' or 'ref2va'.")
            extra_attrs["workflow"] = h3_workflow

        # Discover pipeline components (diffusers layout)
        components = discover_pipeline_components(checkpoint_path)
        if h3_workflow == "ref2va":
            if "transformer_ref" not in components:
                raise ValueError("MiniMax-H3 ref2va requires the transformer_ref checkpoint.")
            components[PipelineComponent.TRANSFORMER] = components.pop("transformer_ref")
        component_config_dicts: Dict[str, Dict[str, Any]] = {}

        if components:
            # ---------- Diffusers directory layout ----------
            if component not in components:
                raise ValueError(
                    f"Component '{component}' not found. Available: {list(components.keys())}"
                )
            config_path = components[component]
            if not config_path.exists():
                raise ValueError(f"Config not found at {config_path}")

            for component_name, component_config_path in components.items():
                with open(component_config_path) as f:
                    component_config_dicts[component_name] = json.load(f)
            if model_index.get("_class_name") in (
                "Flux3ModularPipeline",
                "Flux3DistilledModularPipeline",
            ):
                from .models.flux3.variants import apply_variant_quantization

                component_config_dicts = apply_variant_quantization(
                    str(checkpoint_path),
                    component_config_dicts,
                    resolved_pipeline_config.get("variant"),
                    args.quant_config if args else None,
                )

            config_dict = component_config_dicts[component]
            pretrained_config = SimpleNamespace(**config_dict)

            # Ensure _name_or_path is set so TeaCache coefficient matching works.
            if not getattr(pretrained_config, "_name_or_path", None):
                pretrained_config._name_or_path = str(checkpoint_path)

            if model_index_path.exists():
                if "boundary_ratio" in model_index and "transformer_2" in model_index:
                    transformer_2_spec = model_index.get("transformer_2")
                    if transformer_2_spec and transformer_2_spec[0] is not None:
                        pretrained_config.boundary_ratio = model_index["boundary_ratio"]
                if "expand_timesteps" in model_index:
                    pretrained_config.expand_timesteps = bool(model_index["expand_timesteps"])
        else:
            # ---------- Native checkpoint formats ----------
            native_config = cls._try_load_safetensors_config(checkpoint_path)

            if native_config is not None:
                if "transformer" in native_config and (
                    "vae" in native_config or "audio_vae" in native_config
                ):
                    from .models.ltx23.pipeline_ltx23 import detect_native_ltx_pipeline

                    if detect_native_ltx_pipeline(native_config) == "LTX23Pipeline":
                        ltx23_workflow = resolved_pipeline_config.get("workflow", "generation")
                        if ltx23_workflow not in ("generation", "retake"):
                            raise ValueError("LTX-2.3 workflow must be 'generation' or 'retake'.")
                transformer_dict = native_config.get("transformer", {})
                component_config_dicts["transformer"] = transformer_dict
                transformer_2_dict = native_config.get("transformer_2")
                if isinstance(transformer_2_dict, dict):
                    component_config_dicts["transformer_2"] = transformer_2_dict
                pretrained_config = SimpleNamespace(**transformer_dict)
                if not getattr(pretrained_config, "_name_or_path", None):
                    pretrained_config._name_or_path = str(checkpoint_path)
                extra_attrs["monolithic_safetensors_config"] = native_config

                # quantization_config lives as a separate safetensors metadata
                # key, not inside the transformer section. Propagate it so
                # the quant-config resolution below can pick it up.
                if "quantization_config" in native_config:
                    qc = native_config["quantization_config"]
                    # ModelOpt prefixes module names with the wrapped model
                    # attribute (e.g. "velocity_model.proj_out"). Strip that
                    # wrapper prefix so the ignore list matches TRT-LLM names.
                    _MODELOPT_WRAPPER_PREFIXES = (
                        "model.diffusion_model.",
                        "velocity_model.",
                        "denoiser.",
                        "unet.",
                        "dit.",
                    )
                    if "ignore" in qc and qc["ignore"]:
                        cleaned = []
                        for entry in qc["ignore"]:
                            for wp in _MODELOPT_WRAPPER_PREFIXES:
                                if entry.startswith(wp):
                                    entry = entry[len(wp) :]
                                    break
                            cleaned.append(entry)
                        qc["ignore"] = cleaned
                    pretrained_config.quantization_config = qc
            elif (
                is_longlive2_checkpoint(checkpoint_path)
                # Keep a native LTX config error if quantization metadata is invalid.
                and cls._try_load_safetensors_config(checkpoint_path, detect_pipeline=True) is None
            ):
                # The native LongLive checkpoint contains the fixed 5B denoiser.
                pretrained_config = SimpleNamespace(_name_or_path=str(checkpoint_path))
                component_config_dicts[component] = vars(pretrained_config)
                if "enable" not in torch_compile_cfg.model_fields_set:
                    # This target requires eager execution.
                    torch_compile_cfg = torch_compile_cfg.model_copy(update={"enable": False})
            else:
                raise ValueError(
                    f"Config not found at {checkpoint_dir}. "
                    "Expected model_index.json or modular_model_index.json "
                    "(Diffusers), or "
                    "safetensors with embedded config metadata."
                )

        user_quant = args.quant_config if args else None
        primary_quant = cls._resolve_quant_config(
            user_quant, getattr(pretrained_config, "quantization_config", None)
        )
        quant_config, quant_config_dict, dynamic_weight_quant, dynamic_activation_quant = (
            primary_quant
        )
        transformer_quant_configs = {component.value: primary_quant}
        if "transformer_2" in component_config_dicts:
            if components:
                # Diffusers stores each expert's quantization metadata in its own config.
                transformer_quant_configs["transformer_2"] = cls._resolve_quant_config(
                    user_quant, component_config_dicts["transformer_2"].get("quantization_config")
                )
            else:
                # Single-safetensors components share the top-level quantization metadata.
                transformer_quant_configs["transformer_2"] = primary_quant

        transformer_quant_algos = [
            config[0].quant_algo for config in transformer_quant_configs.values()
        ]
        if runtime_lora_cfg is not None:
            targets = runtime_lora_cfg.target_components or list(transformer_quant_configs)
            for name in targets:
                resolved = transformer_quant_configs.get(name)
                if resolved is not None and resolved[0].quant_algo is not None:
                    raise ValueError(
                        "runtime_lora_config does not currently support VisualGen weight "
                        f"quantization ({name}: {resolved[0].quant_algo}). Fuse the adapter into "
                        "a full-precision checkpoint first, or set "
                        "runtime_lora_config.target_components to unquantized transformer components."
                    )

        # Keep VAE precision independent from the transformer. Reuse the
        # established QuantConfig schema and ModelOpt ``ignore`` parser, but do
        # not reuse the transformer instance: component routing by name pattern
        # cannot represent BF16 transformer + FP4 VAE (or the reverse).
        user_vae_quant = args.vae_config.quant_conv_config if args else None
        vae_component_config = component_config_dicts.get(PipelineComponent.VAE.value, {})
        checkpoint_vae_quant = vae_component_config.get("quantization_config")
        if isinstance(user_vae_quant, dict):
            (
                vae_conv_quant_config,
                vae_conv_dynamic_weight_quant,
                vae_conv_dynamic_activation_quant,
            ) = cls.load_vae_conv_quant_config(user_vae_quant, checkpoint_vae_quant)
        elif isinstance(user_vae_quant, QuantConfig):
            vae_conv_quant_config = user_vae_quant
            vae_conv_dynamic_weight_quant = None
            vae_conv_dynamic_activation_quant = None
        else:
            vae_conv_quant_config = None
            vae_conv_dynamic_weight_quant = None
            vae_conv_dynamic_activation_quant = None

        # MiniMax-H3 selects its own quantization kernels.
        if family != "MiniMaxH3ModularPipeline":
            if QuantAlgo.NVFP4 in transformer_quant_algos:
                from tensorrt_llm._torch.modules.linear import NVFP4LinearMethod

                NVFP4LinearMethod.use_tunable_quantize = True

            if QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN in transformer_quant_algos:
                from tensorrt_llm._torch.modules.linear import FP8RowwiseLinearMethod

                FP8RowwiseLinearMethod.use_tunable_quantize = True

        recipe = attention_cfg.quant_attention_config
        needs_quant_ignore_state = any(
            getattr(quant[0], "ignore_steps", []) for quant in transformer_quant_configs.values()
        ) or (recipe is not None and bool(recipe.ignore_steps))
        attention_metadata_state = (
            create_attention_metadata_state()
            if attention_cfg.backend in ("TRTLLM", "FLASHINFER") or needs_quant_ignore_state
            else None
        )

        device = kwargs.pop("device", "cuda")

        pipeline_config = cls(
            quant_config=quant_config,
            vae_conv_quant_config=vae_conv_quant_config,
            vae_conv_dynamic_weight_quant=vae_conv_dynamic_weight_quant,
            vae_conv_dynamic_activation_quant=vae_conv_dynamic_activation_quant,
            quant_config_dict=quant_config_dict,
            dynamic_weight_quant=dynamic_weight_quant,
            force_dynamic_quantization=dynamic_activation_quant,
            # Sub-configs from VisualGenArgs
            compilation=compilation_cfg,
            torch_compile=torch_compile_cfg,
            cuda_graph=cuda_graph_cfg,
            batching=batching_cfg,
            cpu_offload_config=offload_cfg,
            attention=attention_cfg,
            attention_metadata_state=attention_metadata_state,
            parallel=parallel_cfg,
            cache=cache_cfg,
            device=device,
            runtime_lora=runtime_lora_cfg,
            enable_layerwise_nvtx_marker=enable_layerwise_nvtx_marker,
            skip_create_weights_in_init=True,
            extra_attrs=extra_attrs,
            **kwargs,
        )

        for component_name, config_dict in component_config_dicts.items():
            if component_name == component:
                component_pretrained_config = pretrained_config
            else:
                component_pretrained_config = SimpleNamespace(**config_dict)
                if not getattr(component_pretrained_config, "_name_or_path", None):
                    component_pretrained_config._name_or_path = getattr(
                        pretrained_config, "_name_or_path", ""
                    )
            pipeline_config.model_configs[component_name] = pipeline_config._make_model_config(
                component_name,
                component_pretrained_config,
                transformer_quant_configs.get(component_name),
            )

        if not pipeline_config.model_configs:
            pipeline_config.model_configs["transformer"] = pipeline_config._make_model_config(
                "transformer",
                pretrained_config,
            )

        return pipeline_config
