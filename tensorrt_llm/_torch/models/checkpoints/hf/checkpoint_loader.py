# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

from tensorrt_llm._torch.models.checkpoints.base_checkpoint_loader import \
    BaseCheckpointLoader
from tensorrt_llm._torch.models.checkpoints.base_config_loader import \
    BaseConfigLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import \
    BaseWeightLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import \
    BaseWeightMapper
from tensorrt_llm._torch.models.checkpoints.checkpoint_catalog import \
    CheckpointCatalog
from tensorrt_llm._torch.models.checkpoints.hf.config_loader import \
    HfConfigLoader
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import \
    HfWeightLoader
from tensorrt_llm._torch.models.modeling_utils import register_checkpoint_loader
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy
from tensorrt_llm.mapping import Mapping


@register_checkpoint_loader(CheckpointFormat.HF)
class HfCheckpointLoader(BaseCheckpointLoader):

    def __init__(self,
                 *,
                 weight_loader: Optional[BaseWeightLoader] = None,
                 weight_mapper: Optional[BaseWeightMapper] = None,
                 config_loader: Optional[BaseConfigLoader] = None):
        if weight_loader is None:
            self._weight_loader = self.get_default_weight_loader()
        else:
            self._weight_loader = weight_loader
        if config_loader is None:
            self._config_loader = self.get_default_config_loader()
        else:
            self._config_loader = config_loader
        self._weight_mapper = weight_mapper
        self._checkpoint_format = CheckpointFormat.HF

    def cleanup(self) -> None:
        # Clean up weight mapper first as it may hold model references
        if self._weight_mapper is not None:
            self._weight_mapper.cleanup()
            self._weight_mapper = None

        if self._weight_loader is not None:
            self._weight_loader.cleanup()
            self._weight_loader = None

        if self._config_loader is not None:
            self._config_loader.cleanup()
            self._config_loader = None

    def get_default_weight_loader(self) -> HfWeightLoader:
        return HfWeightLoader()

    def uses_context_only_lazy_loading(self, model: Any) -> bool:
        """Whether reading for this model keeps the tensors it does not own lazy.

        Only the built-in HF checkpoint and weight loaders do this, and only
        for a context-only worker. Such a read must not read the whole
        checkpoint ahead.

        Args:
            model: target model passed to the read, or None
        """
        return (type(self) is HfCheckpointLoader
                and type(self.weight_loader) is HfWeightLoader
                and getattr(getattr(model, "model", None),
                            "disagg_context_only", False) is True)

    def load_weights(self, checkpoint_dir: str, mapping: Mapping,
                     **kwargs) -> dict[str, Any]:
        """Keep omitted decoder tensors lazy on a context-only worker."""
        if self.uses_context_only_lazy_loading(kwargs.get("model")):
            # The model remapper drops unowned keys before touching their
            # slices. Eager loading or read-ahead would read those bytes anyway.
            loader = self.weight_loader
            # `uses_context_only_lazy_loading` accepts only the built-in loader.
            assert isinstance(loader, HfWeightLoader)
            loader._reset_checkpoint_io_status()
            status = loader._last_checkpoint_io_status
            status.selected = CheckpointIOPolicy.NATIVE
            if loader.checkpoint_io_policy != CheckpointIOPolicy.NATIVE:
                status.fallback_reason = (
                    "context-only model loading requires lazy safetensors "
                    "without full-checkpoint read-ahead")
            # The remapper keeps each owned tensor whole on the host. A private
            # copy for each rank can exhaust host memory, so map the files.
            use_consolidated = kwargs.get("use_consolidated", False)
            weights = loader._load_lazy_safetensors(checkpoint_dir,
                                                    use_consolidated,
                                                    file_backed=True)
            status.effective = CheckpointIOPolicy.NATIVE
            loader._log_checkpoint_io_status()
            return weights
        return super().load_weights(checkpoint_dir, mapping=mapping, **kwargs)

    def get_default_config_loader(self) -> HfConfigLoader:
        return HfConfigLoader()

    def build_checkpoint_catalog(self, checkpoint_dir: str,
                                 **kwargs) -> CheckpointCatalog | None:
        """Inspect metadata only for the exact built-in eager HF loader path."""
        if (type(self) is not HfCheckpointLoader
                or type(self.weight_loader) is not HfWeightLoader):
            return None
        return self.weight_loader.build_checkpoint_catalog(
            checkpoint_dir,
            use_consolidated=kwargs.get("use_consolidated", False),
        )

    @property
    def weight_loader(self) -> BaseWeightLoader:
        return self._weight_loader

    @property
    def weight_mapper(self) -> Optional[BaseWeightMapper]:
        return self._weight_mapper

    @weight_mapper.setter
    def weight_mapper(self, value: BaseWeightMapper) -> None:
        self._weight_mapper = value

    @property
    def config_loader(self) -> Optional[BaseConfigLoader]:
        return self._config_loader

    @property
    def checkpoint_format(self) -> CheckpointFormat:
        return self._checkpoint_format


def checkpoint_io_policy_metadata(
        checkpoint_loader: BaseCheckpointLoader, *,
        weights_preloaded: bool) -> dict[str, str | bool | None] | None:
    """Snapshot observed policy for loads using the built-in HF weight loader.

    Args:
        checkpoint_loader: Loader whose completed weight load is observed.
        weights_preloaded: Whether the load wrote the weights into the model
            directly (MX P2P) instead of reading the checkpoint.

    Returns:
        A detached policy snapshot, or None for unsupported or unobserved loads.
    """
    if (weights_preloaded
            or not isinstance(checkpoint_loader, HfCheckpointLoader)
            or type(checkpoint_loader.weight_loader) is not HfWeightLoader):
        return None
    status = checkpoint_loader.weight_loader.last_checkpoint_io_status
    if status.effective not in (CheckpointIOPolicy.NATIVE,
                                CheckpointIOPolicy.PREFETCH,
                                CheckpointIOPolicy.READ_AHEAD):
        return None
    return {
        "requested": status.requested,
        "selected": status.selected,
        "activated": status.activated,
        "effective": status.effective,
        "fallback_reason": status.fallback_reason,
    }
