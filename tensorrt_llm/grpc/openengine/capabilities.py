# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared capability resolution for OpenEngine Control and Generate."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Collection, Mapping

from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.registry import (
    MULTIMODAL_PLACEHOLDER_REGISTRY,
    BaseMultimodalInputProcessor,
)

from .kv_events import data_parallel_size, events_config

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile

# The adapter can translate these OpenEngine fields into GuidedDecodingParams.
ADAPTER_GUIDES = frozenset(
    {"json_schema", "regex", "ebnf_grammar", "structural_tag", "json_object"}
)
GUIDE_SUPPORT_BY_BACKEND: dict[str, frozenset[str]] = {
    "xgrammar": ADAPTER_GUIDES,
    "llguidance": frozenset({"json_schema", "regex", "ebnf_grammar", "json_object"}),
}


class RemoteCapabilitiesUnavailable(RuntimeError):
    """The remote frontend has no engine capability cache."""


@dataclass(frozen=True)
class MediaCapabilities:
    """Media support shared by Control and Generate."""

    placeholder_templates: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "placeholder_templates", MappingProxyType(dict(self.placeholder_templates))
        )

    def __hash__(self) -> int:
        return hash(frozenset(self.placeholder_templates.items()))

    @property
    def modalities(self) -> frozenset[str]:
        """Modalities supported by both the model and request mapper."""
        return frozenset(self.placeholder_templates)

    def placeholder(self, modality: str, item_number: int) -> str:
        """Format the model placeholder for a one-based media item."""
        return self.placeholder_templates[modality].format(item_number)


def remote_engine_capabilities(llm: object) -> CapabilityCache | None:
    """Return the live capability cache only for an explicit engine.v1 frontend."""
    executor = getattr(llm, "_executor", None)
    if (
        getattr(llm, "_is_remote_engine_frontend", False) is True
        or getattr(executor, "is_external_grpc_engine", False) is True
    ):
        cache = getattr(executor, "capabilities", None)
        if cache is None:
            raise RemoteCapabilitiesUnavailable("Remote engine capabilities are unavailable")
        return cache
    return None


def supported_guides(backend: str | None) -> frozenset[str]:
    """Guides `backend` can build; empty when none can be.

    With no backend configured the engine never builds a grammar and drops the
    per-request guided params silently, so accepting the request would return
    unconstrained text as a success. Failing closed here also keeps Generate
    aligned with GetModelInfo, which reports guided decoding unsupported for
    that engine.
    """
    if not backend:
        return frozenset()
    return GUIDE_SUPPORT_BY_BACKEND.get(backend.lower(), frozenset())


def openengine_guides(llm: object) -> frozenset[str]:
    """Return guide kinds supported by both the adapter and the engine."""
    return _guides(llm, remote_engine_capabilities(llm))


def _guides(llm: object, remote: CapabilityCache | None) -> frozenset[str]:
    if remote is not None:
        return remote.guided_modes & ADAPTER_GUIDES
    backend = getattr(getattr(llm, "args", None), "guided_decoding_backend", None)
    return supported_guides(str(backend) if backend else None)


@dataclass(frozen=True)
class OpenEngineFacts:
    """Engine limits and routing decisions for a single OpenEngine RPC."""

    remote: CapabilityCache | None
    tp: int | None
    pp: int | None
    cp: int | None
    dp_size: int | None
    dp_targeting: bool
    omit_dp_hints: bool
    max_seq_len: int | None
    max_batch_size: int | None
    max_num_tokens: int | None
    tokens_per_block: int | None
    guided_modes: frozenset[str]
    supports_cache_salt: bool
    disagg_supported: bool = False
    disagg_transfer_backend: str = ""
    supports_subagent_affinity: bool = False
    supports_kv_events: bool = False
    kv_hash_algo: str = ""

    @property
    def supports_dp_targeting(self) -> bool:
        """Require a known rank range before advertising explicit targeting."""
        return self.dp_targeting and self.dp_size is not None

    @property
    def routable_dp_size(self) -> int | None:
        """Expose one worker when the engine owns placement across known ranks."""
        return 1 if self.dp_size is not None and not self.supports_dp_targeting else self.dp_size

    def supports_disagg_request_type(self, request_type: str) -> bool:
        """Return whether the engine accepts a disaggregated ``request_type``."""
        if self.remote is None:
            return True
        return self.remote.supports_disagg_request_type(request_type)


def _kv_transfer_backend_for(args: object, remote: CapabilityCache | None) -> str:
    if remote is not None:
        return remote.disagg_transfer_backend if remote.supports_disagg else ""
    cache_config = getattr(args, "cache_transceiver_config", None)
    if cache_config is None:
        return ""
    backend = getattr(cache_config, "backend", None)
    return str(backend) if backend else "DEFAULT"


def resolve_kv_transfer_backend(llm: object, facts: OpenEngineFacts | None = None) -> str:
    """Resolve the active KV transfer backend name, or ``""`` when disagg is off."""
    if facts is not None:
        return facts.disagg_transfer_backend
    remote = remote_engine_capabilities(llm)
    return _kv_transfer_backend_for(getattr(llm, "args", None), remote)


def resolve_engine_facts(llm: object, profile: ExecutionProfile | None = None) -> OpenEngineFacts:
    """Resolve Control and Generate inputs afresh after each capability update."""
    remote = remote_engine_capabilities(llm)
    if remote is not None:
        from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

        # The proxy thread replaces the protobuf on update. Pin it for the whole RPC.
        remote = CapabilityCache(remote.capabilities)
    args = getattr(llm, "args", None)
    topology = remote.parallelism if remote is not None else None
    model = remote.model if remote is not None else args
    kv = remote.capabilities.kv if remote is not None else getattr(args, "kv_cache_config", None)
    transfer_backend = _kv_transfer_backend_for(args, remote)
    dp_size = topology.attention_dp_size if topology else data_parallel_size(llm)
    if profile is not None and not profile.enable_attention_dp:
        dp_size = 1
    return OpenEngineFacts(
        remote=remote,
        tp=topology.tp if topology else getattr(args, "tensor_parallel_size", None),
        pp=topology.pp if topology else getattr(args, "pipeline_parallel_size", None),
        cp=topology.cp if topology else getattr(args, "context_parallel_size", None),
        dp_size=dp_size,
        dp_targeting=topology is None or topology.dp_targeting,
        omit_dp_hints=topology is not None and topology.omit_dp_hints,
        max_seq_len=getattr(model, "max_seq_len", None),
        max_batch_size=profile.max_batch_size
        if profile
        else getattr(model, "max_batch_size", None),
        max_num_tokens=getattr(model, "max_num_tokens", None),
        tokens_per_block=getattr(kv, "tokens_per_block", None),
        guided_modes=_guides(llm, remote),
        supports_cache_salt=remote is None or remote.supports_cache_salt,
        disagg_supported=(remote.supports_disagg if remote is not None else bool(transfer_backend)),
        disagg_transfer_backend=transfer_backend,
        supports_subagent_affinity=(
            remote.supports_subagent_affinity and remote.supports_conversation_id
            if remote is not None
            else False
        ),
        supports_kv_events=remote.supports_kv_events if remote is not None else False,
        kv_hash_algo=(str(getattr(kv, "hash_algo", "") or "") if remote is not None else ""),
    )


def _loaded_model_type(llm: Any) -> str:
    """Return the top-level model type for the loaded input processor."""
    input_processor = getattr(llm, "input_processor", None)
    config = getattr(input_processor, "config", None) or getattr(llm, "_hf_model_config", None)
    if config is None:
        return ""
    return resolve_top_level_model_type(config)


def supports_image_routing(llm: Any, modalities: Collection[str]) -> bool:
    """Whether the loaded model exposes the validated image KV-event contract."""
    processor_config = getattr(getattr(llm, "input_processor", None), "config", None)
    if "image" not in modalities or resolve_top_level_model_type(processor_config) != "qwen3_vl":
        return False
    cache = getattr(llm.args, "kv_cache_config", None)
    return (
        getattr(llm.args, "cache_transceiver_config", None) is None
        and getattr(cache, "use_kv_cache_manager_v2", False) is True
        and getattr(cache, "enable_block_reuse", False) is True
        and events_config(llm) is not None
    )


def resolve_media_capabilities(
    llm: Any, implemented_modalities: Collection[str], *, encoder_handoff: bool = False
) -> MediaCapabilities:
    """Intersect model support with implemented request handlers.

    A live registered processor prevents registry-only false positives.
    """
    # The engine.v1 client rejects multimodal input even if the frontend loads a VLM processor.
    if remote_engine_capabilities(llm) is not None:
        return MediaCapabilities({})
    input_processor = getattr(llm, "input_processor", None)
    if getattr(getattr(llm, "args", None), "disable_mm_encoder", False) and not encoder_handoff:
        return MediaCapabilities({})

    model_type = _loaded_model_type(llm)
    if not model_type:
        return MediaCapabilities({})
    if not isinstance(input_processor, BaseMultimodalInputProcessor):
        registered_model_type = getattr(type(input_processor), "_registered_model_type", None)
        if registered_model_type != model_type:
            return MediaCapabilities({})
        if not callable(input_processor):
            return MediaCapabilities({})

    supported_modalities = getattr(input_processor, "supported_modalities", frozenset())
    placeholders = {
        modality: MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(model_type, modality)
        for modality in implemented_modalities
        if modality in supported_modalities
        and MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(model_type, modality)
    }
    # Fail startup before Control advertises a malformed template.
    for modality, template in placeholders.items():
        try:
            template.format(1)
        except (IndexError, KeyError, ValueError) as error:
            raise RuntimeError(
                f"invalid multimodal placeholder for model type '{model_type}' "
                f"and modality '{modality}': {error}"
            ) from error
    return MediaCapabilities(placeholders)


__all__ = [
    "ADAPTER_GUIDES",
    "GUIDE_SUPPORT_BY_BACKEND",
    "MediaCapabilities",
    "OpenEngineFacts",
    "RemoteCapabilitiesUnavailable",
    "openengine_guides",
    "remote_engine_capabilities",
    "resolve_engine_facts",
    "resolve_kv_transfer_backend",
    "resolve_media_capabilities",
    "supported_guides",
    "supports_image_routing",
]
