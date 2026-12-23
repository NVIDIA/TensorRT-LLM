# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from typing import TYPE_CHECKING, Any

from tensorrt_llm.checkpoint_format import CheckpointFormat

from ..conversation_params import ConversationParams
from ..disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from ..kv_hints import KvHintAction, KvHintsEnvelope, KvHintsInput
from ..sampling_params import GuidedDecodingParams, SamplingParams
from ..scheduling_params import SchedulingParams
from .thinking_budget import (ThinkingBudgetLogitsProcessor,
                              add_thinking_budget_logits_processor)

if TYPE_CHECKING:
    from ..executor.mpi_session import MpiCommSession
    from ..executor.request import LoRARequest
    from ..executor.utils import RequestError
    from .async_llm import AsyncLLM
    from .engine_client.result import CompletionOutput
    from .llm import LLM, RequestOutput
    # yapf: disable
    from .llm_args import (AttentionDpConfig, AutoDecodingConfig,
                           AutoTunerNvMMHConfig, BlockReuseConfig,
                           CacheTransceiverConfig, CalibConfig,
                           CapacitySchedulerPolicy, CheckpointIOPolicy,
                           ColdPageQuantizationCompressionConfig,
                           ContextChunkingPolicy, CudaGraphConfig,
                           DecodeCudaGraphConfig, DeepSeekSparseAttentionConfig,
                           DeepSeekV4SparseAttentionConfig,
                           DFlashDecodingConfig, DirectPeerCopyConfig,
                           DraftTargetDecodingConfig, DSparkDecodingConfig,
                           DynamicBatchConfig, Eagle3DecodingConfig,
                           EagleDecodingConfig, EncodeCudaGraphConfig,
                           EncodeExtraInputSpec, ExecutorMemoryType,
                           KvCacheConfig, KVEventsConfig, LlmArgs, LoraConfig,
                           MambaStateConfig, MemoryMonitorConfig,
                           MiniMaxM3SparseAttentionConfig, MoeConfig,
                           MTPDecodingConfig, MultimodalConfig,
                           NGramDecodingConfig, PARDDecodingConfig,
                           PrefillCudaGraphBackend, PrometheusMetricsConfig,
                           PromptTokenCacheConfig, QSASparseAttentionConfig,
                           ReorderRequestPolicyConfig,
                           RocketSparseAttentionConfig, RuntimeMemoryStatus,
                           SADecodingConfig, SAEnhancerConfig,
                           SaveHiddenStatesDecodingConfig, SchedulerConfig,
                           SkipSoftmaxAttentionConfig, SleepConfig,
                           SparseKvCacheOffloadConfig, TorchCompileConfig,
                           TorchLlmArgs, TriAttentionKvCacheCompressionConfig,
                           UserProvidedDecodingConfig)
    # yapf: enable
    from .llm_utils import KvCacheRetentionConfig, QuantAlgo, QuantConfig
    from .mm_encoder import MultimodalEncoder

# Engine modules (including models.modeling_utils and _torch.peft.lora.config)
# import llmapi.utils during startup. Resolve re-exports that depend on the
# engine or llm_args only when requested, so either layer can be imported first.
_LLM_ARGS_EXPORTS = (
    "AttentionDpConfig",
    "AutoDecodingConfig",
    "AutoTunerNvMMHConfig",
    "BlockReuseConfig",
    "CacheTransceiverConfig",
    "CalibConfig",
    "CapacitySchedulerPolicy",
    "CheckpointIOPolicy",
    "ColdPageQuantizationCompressionConfig",
    "ContextChunkingPolicy",
    "CudaGraphConfig",
    "DecodeCudaGraphConfig",
    "DeepSeekSparseAttentionConfig",
    "DeepSeekV4SparseAttentionConfig",
    "DFlashDecodingConfig",
    "DirectPeerCopyConfig",
    "DraftTargetDecodingConfig",
    "DSparkDecodingConfig",
    "DynamicBatchConfig",
    "Eagle3DecodingConfig",
    "EagleDecodingConfig",
    "EncodeCudaGraphConfig",
    "EncodeExtraInputSpec",
    "ExecutorMemoryType",
    "KvCacheConfig",
    "KVEventsConfig",
    "LlmArgs",
    "LoraConfig",
    "MambaStateConfig",
    "MemoryMonitorConfig",
    "MiniMaxM3SparseAttentionConfig",
    "MoeConfig",
    "MTPDecodingConfig",
    "MultimodalConfig",
    "NGramDecodingConfig",
    "PARDDecodingConfig",
    "PrefillCudaGraphBackend",
    "PrometheusMetricsConfig",
    "PromptTokenCacheConfig",
    "QSASparseAttentionConfig",
    "ReorderRequestPolicyConfig",
    "RocketSparseAttentionConfig",
    "RuntimeMemoryStatus",
    "SADecodingConfig",
    "SAEnhancerConfig",
    "SaveHiddenStatesDecodingConfig",
    "SchedulerConfig",
    "SkipSoftmaxAttentionConfig",
    "SleepConfig",
    "SparseKvCacheOffloadConfig",
    "TorchCompileConfig",
    "TorchLlmArgs",
    "TriAttentionKvCacheCompressionConfig",
    "UserProvidedDecodingConfig",
)

_LAZY_EXPORTS = {
    **dict.fromkeys(_LLM_ARGS_EXPORTS, ".llm_args"),
    "AsyncLLM": ".async_llm",
    "CompletionOutput": ".engine_client.result",
    "KvCacheRetentionConfig": ".llm_utils",
    "LLM": ".llm",
    "LoRARequest": "..executor.request",
    "MpiCommSession": "..executor.mpi_session",
    "MultimodalEncoder": ".mm_encoder",
    "QuantAlgo": ".llm_utils",
    "QuantConfig": ".llm_utils",
    "RequestError": "..executor.utils",
    "RequestOutput": ".llm",
}

_LAZY_SUBMODULES = frozenset({"llm", "llm_args", "llm_utils", "mm_encoder"})
_FORWARDING_SUBMODULES = frozenset({"mpi_session"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        try:
            return import_module(f".{name}", __name__)
        except AttributeError as exc:
            raise ImportError(
                f"cannot import name {name!r} from {__name__!r}: {exc}",
                name=__name__,
            ) from exc
    if name in _FORWARDING_SUBMODULES:
        try:
            return import_module(f"{__name__}.{name}")
        except AttributeError as exc:
            raise ImportError(
                f"cannot import name {name!r} from {__name__!r}: {exc}",
                name=__name__,
            ) from exc
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(module_name, __name__)
        value = getattr(module, name)
    except AttributeError as exc:
        raise ImportError(
            f"cannot import name {name!r} from {__name__!r}: {exc}",
            name=__name__,
        ) from exc
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(
        set(globals()) | _LAZY_EXPORTS.keys() | _LAZY_SUBMODULES
        | _FORWARDING_SUBMODULES)


__all__ = [
    'LLM',
    'AsyncLLM',
    'ExecutorMemoryType',
    'RuntimeMemoryStatus',
    'SleepConfig',
    'MemoryMonitorConfig',
    'MultimodalEncoder',
    'CompletionOutput',
    'RequestOutput',
    'GuidedDecodingParams',
    'SamplingParams',
    'KvHintAction',
    'KvHintsEnvelope',
    'KvHintsInput',
    'DisaggregatedParams',
    'ConversationParams',
    'DisaggScheduleStyle',
    'BlockReuseConfig',
    'KvCacheConfig',
    'KVEventsConfig',
    'MambaStateConfig',
    'KvCacheRetentionConfig',
    'CudaGraphConfig',
    'DecodeCudaGraphConfig',
    'EncodeCudaGraphConfig',
    'EncodeExtraInputSpec',
    'MoeConfig',
    'EagleDecodingConfig',
    'Eagle3DecodingConfig',
    'MTPDecodingConfig',
    'SchedulerConfig',
    'CapacitySchedulerPolicy',
    'CheckpointIOPolicy',
    'CheckpointFormat',
    'QuantConfig',
    'QuantAlgo',
    'CalibConfig',
    'RequestError',
    'MpiCommSession',
    'ContextChunkingPolicy',
    'DynamicBatchConfig',
    'CacheTransceiverConfig',
    'DirectPeerCopyConfig',
    'NGramDecodingConfig',
    'PARDDecodingConfig',
    'DFlashDecodingConfig',
    'DSparkDecodingConfig',
    'SADecodingConfig',
    'SAEnhancerConfig',
    'UserProvidedDecodingConfig',
    'TorchCompileConfig',
    'DraftTargetDecodingConfig',
    'LlmArgs',
    'TorchLlmArgs',
    'AutoDecodingConfig',
    'AutoTunerNvMMHConfig',
    'AttentionDpConfig',
    'LoraConfig',
    'LoRARequest',
    'SaveHiddenStatesDecodingConfig',
    'RocketSparseAttentionConfig',
    'QSASparseAttentionConfig',
    'ReorderRequestPolicyConfig',
    'DeepSeekSparseAttentionConfig',
    'DeepSeekV4SparseAttentionConfig',
    'MiniMaxM3SparseAttentionConfig',
    'SparseKvCacheOffloadConfig',
    'SchedulingParams',
    'SkipSoftmaxAttentionConfig',
    'ColdPageQuantizationCompressionConfig',
    'TriAttentionKvCacheCompressionConfig',
    'PrometheusMetricsConfig',
    'PromptTokenCacheConfig',
    'PrefillCudaGraphBackend',
    'ThinkingBudgetLogitsProcessor',
    'add_thinking_budget_logits_processor',
    'MultimodalConfig',
]
