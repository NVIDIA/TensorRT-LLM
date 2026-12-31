# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import copy
import dataclasses
import functools
import math
import os
import sys
import types
from contextlib import (AbstractContextManager, ExitStack, contextmanager,
                        nullcontext)
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Literal,
                    Optional, Sequence, TypeGuard, Union)

import numpy as np
import torch
from torch.utils._pytree import tree_flatten

import tensorrt_llm
import tensorrt_llm.bindings.executor as trtllm
from tensorrt_llm._errors import ResourceError, UnsupportedError
from tensorrt_llm._utils import (confidential_compute_enabled, get_sm_version,
                                 is_sm_100f, prefer_pinned,
                                 str_dtype_to_binding, torch_dtype_to_str)
from tensorrt_llm.inputs.multimodal import MultimodalParams

# isort: off
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig, CapacitySchedulerPolicy,
    ColdPageQuantizationCompressionConfig, ContextSchedulingPolicy,
    KVEventsConfig, KvCacheCompressionConfig, KvCacheConfig, LoadFormat,
    MultimodalEncoderSchedulingPolicy, PeftCacheConfig, SchedulerConfig,
    SparseAttentionConfig, SpeculativeConfig, TorchLlmArgs, WaitingQueuePolicy)
# isort: on
from tensorrt_llm._torch.peft.lora.config import (
    LoraConfig, get_default_trtllm_modules_to_hf_modules)
from tensorrt_llm._torch.peft.lora.manager import (load_torch_lora,
                                                   supports_native_fp8_lora)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

from ..attention.backends import resolve_sparse_attn_kv_cache_manager
from ..attention.backends.interface import AttentionRuntimeFeatures
from ..attention.backends.sparse.params import \
    get_indexer_mqa_logits_workspace_bytes
from ..disaggregation.kv_cache_transceiver import (AttentionTypeCpp,
                                                   create_kv_cache_transceiver)
from ..distributed.communicator import Distributed, ReduceOp
from ..hostfunc import set_low_latency_dispatch
from ..memory.monitor import names as monitor_names
from ..memory.monitor import providers as monitor_providers
from ..memory.monitor import startup as monitor_startup
from ..memory.monitor.providers.kv_cache import (KvCacheProviderV1,
                                                 KvCacheProviderV2)
from ..model_config import ModelConfig, _get_kv_cache_layer_specs
from ..models.modeling_multimodal_mixin import (MultimodalModelMixin,
                                                _active_encoder_layout,
                                                _run_encoder_on_replica)

# isort: off
from ..models.modeling_utils import (
    _resolve_target_or_model_hook, declares_recurrent_state,
    get_model_config_recurrent_state_spec, model_class_of,
    resolve_attention_backend_cls, resolve_mamba_lora_projection_dims,
    resolve_recurrent_kv_cache_manager_cls,
    resolve_requires_kv_cache_manager_v2)
# isort: on
from ..modules.dwdp.dense.manager import DenseDwdpManager
from ..nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from ..speculative import (draft_prompt_lookahead, get_draft_block_width,
                           get_num_extra_kv_tokens, get_num_spec_layers,
                           get_spec_decoder, should_use_separate_draft_kv_cache)
from ..speculative.dflash_attention import (DFLASH_FOLDED_DECODE_LOWERING,
                                            dflash_trtllm_supports_page_size)
from ..speculative.spec_sampler_base import (
    SpecSampler, model_target_logprobs_unsupported_reason)
from ..virtual_memory import preserve_contents
from . import config_utils
from .config_utils import MambaKVCacheParams, _is_sliding_attention_layer
from .config_utils import disagg_role as _disagg_role
from .config_utils import (extract_mamba_kv_cache_params,
                           get_layer_attention_window, is_decode_only,
                           is_kimi_linear, is_mla, resolve_vocab_size,
                           uses_vswa_kv_cache_layout)
from .connectors.kv_cache_connector import KvCacheConnectorManager
from .disagg_gen_prefetch import disagg_gen_prefetch_leases
from .dwdp import DwdpManager
from .engine.lora import make_lora_model_config
from .engine.multimodal import (_mm_dummy_data, _mm_max_call_tokens,
                                _mm_max_tokens_per_item,
                                _set_mm_encoder_capacity, is_multimodal,
                                mm_encoder_disabled, use_mrope)
from .engine.runners.common import get_speculative_model
from .guided_decoder import CapturableGuidedDecoder, GuidedDecoder
from .kv_cache.fp4_mla_layout_hooks import Fp4MlaLayoutHooks
from .kv_cache.kv_cache_manager_v2 import (DRAFT_KV_OPT_IN_KWARGS,
                                           KVCacheLayerOwner, KVCacheLayerSpec,
                                           KVCacheManagerV2, Role,
                                           _resolve_v2_max_attention_window_vec,
                                           kv_cache_buffer_roles)
from .kv_cache.mamba_cache_manager import (CppMambaHybridCacheManager,
                                           MambaHybridCacheManagerV2,
                                           MixedMambaHybridCacheManager,
                                           use_py_mamba_cache_manager)
from .kv_cache.mamba_cache_manager.common import (resolve_mamba_layer_masks,
                                                  resolve_mamba_state_layout)
from .llm_request import ExecutorResponse, LlmRequestState
from .model_engine import ModelEngine
from .py_executor import PyExecutor, PyExecutorResources
from .resource_manager import (BaseResourceManager, KVCacheCompressionManager,
                               KVCacheManager, PeftCacheManager,
                               ResourceManager, ResourceManagerType)
from .runtime_hooks import runtime_hooks_of
from .sampler import TorchSampler
from .sampler.penalties import PenaltyStore
from .scheduler import (BindCapacityScheduler, BindMicroBatchScheduler,
                        KVCacheV2Scheduler, MultimodalEagerEncoderScheduler,
                        MultimodalScheduler, SimpleScheduler,
                        SimpleUnifiedScheduler)
from .scheduler.gen_preemption import (headroom_for_args,
                                       unsupported_headroom_reason)
from .seq_slot_manager import SeqSlotManager

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
    from tensorrt_llm.llmapi.llm_args import (DFlashDecodingConfig,
                                              DSparkDecodingConfig)

    from ..recurrent_state_spec import RecurrentStateSpec
    from .kv_cache.remote_donor import RemoteMemDonor
    from .resource_manager import BaseResourceManager

GB = 1 << 30
_DEFAULT_INDEX_MAPPER_RESERVED_SLOTS = 1
_CONFIDENCE_INDEX_MAPPER_RESERVED_SLOTS = 2

# Page sizes of a standalone drafter's separate KV pool (DFlash, standalone
# DSpark). The pool keeps the target's kv_cache_config.tokens_per_block when it
# is in _DRAFTER_KERNEL_TOKENS_PER_BLOCK, the page sizes every drafter
# block-decode kernel accepts: trtllm-gen MLA decode takes 32 or 64, the CuTe
# DSL MLA decode a divisor of 128 above 1, and the trtllm-gen attention of a GQA
# drafter 16, 32 or 64. Target attention backends and deployment configs set
# other values (FP4 MLA forces 128), and those get
# _STANDALONE_DRAFT_TOKENS_PER_BLOCK, the KvCacheConfig.tokens_per_block
# default. The drafter adopts whatever page size its pool is carved with.
_DRAFTER_KERNEL_TOKENS_PER_BLOCK = frozenset((32, 64))
_STANDALONE_DRAFT_TOKENS_PER_BLOCK = 32

# Aggregated helix that skips KV cache estimation sizes from a fraction of
# free memory; this lower default leaves room for prefill activations.
_HELIX_AGG_FREE_GPU_MEMORY_FRACTION = 0.6

# What an aggregated helix rank without a context-MLA admission cap sends to the
# cross-rank MIN. TorchDist reduces scalars in float64, which holds 2**53
# exactly (sys.maxsize would come back as 2**63).
_NO_CTX_MLA_KV_LEN_CAP = 2**53


def _is_dspark_config(
        config: SpeculativeConfig) -> TypeGuard["DSparkDecodingConfig"]:
    return config.spec_dec_mode.is_dspark()


def _is_dflash_config(
        config: SpeculativeConfig) -> TypeGuard["DFlashDecodingConfig"]:
    return config.spec_dec_mode.is_dflash()


def _cp_splits_kv(mapping: Mapping) -> bool:
    """Whether context parallelism lays the KV cache out other than TP does.

    Ulysses CP keeps the TP layout over its TP x CP ranks (attn_tp_size), so KV
    cache sizing treats it as TP.
    """
    return mapping.cp_size > 1 and not mapping.has_cp_ulysses()


def _cuda_tensor_attributes(obj) -> List[torch.Tensor]:
    """CUDA tensors stored directly as attributes of ``obj``.

    For an ``nn.Module`` these are the tensors it keeps outside its registered
    parameters and buffers, e.g. tables derived from its weights.
    """
    return [
        value for value in vars(obj).values()
        if isinstance(value, torch.Tensor) and value.is_cuda
    ]


def _unique_cuda_storage_bytes(tensors: List[torch.Tensor],
                               exclude: set[int]) -> int:
    """Bytes of the distinct CUDA storages behind ``tensors``.

    Views of one storage count once; storages whose data pointer is in
    ``exclude`` do not count.
    """
    seen = set(exclude)
    total = 0
    for tensor in tensors:
        if not tensor.is_cuda:
            continue
        storage = tensor.untyped_storage()
        if storage.data_ptr() in seen:
            continue
        seen.add(storage.data_ptr())
        total += storage.nbytes()
    return total


def _get_num_reserved_index_slots(spec_config: Optional[SpeculativeConfig],
                                  estimating_kv_cache: bool) -> int:
    """Return IndexMapper headroom required by the execution policy."""
    if getattr(spec_config, "enable_confidence_scheduling", False):
        return (0 if estimating_kv_cache else
                _CONFIDENCE_INDEX_MAPPER_RESERVED_SLOTS)
    return _DEFAULT_INDEX_MAPPER_RESERVED_SLOTS


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_initial_lora_data_type(
    configured_lora_data_type: Optional[torch.dtype],
) -> Optional[torch.dtype]:
    if configured_lora_data_type != torch.float8_e4m3fn:
        return None
    if supports_native_fp8_lora(torch.cuda.get_device_capability()):
        return configured_lora_data_type
    return None


def _has_variable_kv_cache_geometry(model_config: ModelConfig) -> bool:
    layer_specs = _get_kv_cache_layer_specs(model_config)
    return bool(layer_specs) and len({(spec.head_dim, spec.num_kv_heads)
                                      for spec in layer_specs}) > 1


def _register_kv_cache_monitor_providers(
        main: Optional[BaseResourceManager],
        draft: Optional[BaseResourceManager],
        cross: Optional[BaseResourceManager]) -> None:
    """Hand each distinct KV cache pool to the memory monitor."""
    seen = []
    for role, manager in (("main", main), ("draft", draft), ("cross", cross)):
        if manager is None or any(manager is other for other in seen):
            continue
        seen.append(manager)
        provider_cls = KvCacheProviderV2 if isinstance(
            manager, KVCacheManagerV2) else KvCacheProviderV1
        monitor_providers.register_provider(provider_cls(manager, role))


def _non_hybrid_kv_cache_manager_cls(model_config: ModelConfig,
                                     kv_cache_config: KvCacheConfig):
    # Variable per-layer geometry requires V2's per-layer buffer sizes.
    needs_v2 = (kv_cache_config.use_kv_cache_manager_v2 is True
                or _has_variable_kv_cache_geometry(model_config))
    return KVCacheManagerV2 if needs_v2 else KVCacheManager


def kv_cache_manager_v2_incompatible_features(
        max_beam_width: Optional[int]) -> List[str]:
    """Runtime features a V2 manager cannot serve.

    ``KvCacheCreator._validate_or_fallback_kv_cache_manager_v2`` demotes a plain
    V2 manager to ``KVCacheManager`` when this list is non-empty, and rejects the
    model families that require V2 outright. ``resolved_kv_cache_manager_is_v2``
    reads the same list so that callers sizing pools from the manager version
    cannot disagree with the selection itself.

    A KV connector is deliberately not a trigger: it is served through the pool
    layout registration path and no longer forces a fallback. It is not taken as
    a parameter either, so a future caller cannot reintroduce the demotion by
    passing it.
    """
    # The C++ backend supports beam search. Model-specific restrictions are
    # validated by KvCacheCreator before constructing the manager.
    return []


def resolved_kv_cache_manager_is_v2(kv_cache_config: KvCacheConfig,
                                    max_beam_width: Optional[int]) -> bool:
    """Whether the executor will actually hold a V2 manager.

    ``use_kv_cache_manager_v2`` is a request, not the outcome: model loading has
    already resolved ``"auto"``, but a plain model is still demoted to V1 at
    manager-selection time when its runtime features are V2-incompatible. Sizing
    a pool from the request would leave V2 geometry on a V1 executor.
    """
    return (kv_cache_config.use_kv_cache_manager_v2 is True
            and not kv_cache_manager_v2_incompatible_features(max_beam_width))


def _resolve_disagg_transceiver_route(
    cache_transceiver_config: Optional[CacheTransceiverConfig],
) -> tuple[Optional[str], Optional[str]]:
    """Return the effective backend and runtime used for manager routing."""
    if cache_transceiver_config is None:
        return None, None

    backend, _ = cache_transceiver_config._resolve_default_backend()
    runtime = cache_transceiver_config.transceiver_runtime
    if runtime == "auto":
        # Model loading normally resolves ``auto``. Paths that skip model
        # defaults use the global C++ fallback, matching transceiver creation.
        runtime = None
    return backend, runtime


def is_disagg_enabled(
        cache_transceiver_config: Optional[CacheTransceiverConfig]) -> bool:
    """Whether this executor participates in disaggregated serving."""
    return (cache_transceiver_config is not None
            and cache_transceiver_config.backend is not None)


def _validate_recurrent_transfer(manager_cls: type | None, backend: str | None,
                                 runtime: str | None) -> None:
    """Apply any additional transfer restrictions declared by the recurrent manager."""
    validate = getattr(manager_cls, "validate_recurrent_transfer", None)
    if validate is not None:
        validate(backend, runtime)


def get_kv_cache_bounce_reserve_bytes(
        cache_transceiver_config: Optional[CacheTransceiverConfig]) -> int:
    """Device bytes to reserve for the C++ NIXL transfer-agent bounce buffer.

    On sizing paths without a profiling run (unprofiled ``configure_kv_cache_capacity``
    and disaggregated Helix), ``create_kv_cache_transceiver`` allocates the C++
    ``BounceArena`` and ``ExecPool`` device scratch after KV cache sizing completes,
    so reserving their footprint keeps ``kv_cache_bounce_size_mb`` from
    oversubscribing GPU memory. Returns 0 when disagg is disabled, bounce is off,
    backend/runtime is not ``("NIXL", "PYTHON")``, or the pure-Python transfer agent
    is selected.
    """
    if not is_disagg_enabled(cache_transceiver_config):
        return 0
    bounce_mb = cache_transceiver_config.kv_cache_bounce_size_mb
    if bounce_mb <= 0:
        return 0
    backend, runtime = _resolve_disagg_transceiver_route(
        cache_transceiver_config)
    if (backend, runtime) != ("NIXL", "PYTHON"):
        return 0
    from ..disaggregation.base.agent import use_pure_python_transfer_agent

    if use_pure_python_transfer_agent():
        return 0
    from ..disaggregation.nixl.bounce_knobs import estimate_bounce_device_bytes

    return estimate_bounce_device_bytes(
        bounce_mb, cache_transceiver_config.agent_bounce_params)


def _require_python_nixl(model: str,
                         config: Optional[CacheTransceiverConfig],
                         recurrent_manager_cls: type | None = None) -> None:
    backend, runtime = _resolve_disagg_transceiver_route(config)
    if (backend, runtime) != ("NIXL", "PYTHON"):
        raise ValueError(
            f"{model} disaggregated serving requires cache_transceiver_config "
            "backend='NIXL' with transceiver_runtime='PYTHON' "
            f"(got backend={backend!r}, transceiver_runtime={runtime!r}).")
    _validate_recurrent_transfer(recurrent_manager_cls, backend, runtime)


def is_agg_helix(
        mapping: Mapping,
        cache_transceiver_config: Optional[CacheTransceiverConfig]) -> bool:
    """Whether the executor runs aggregated Helix: Helix CP without a cache transceiver."""
    return (mapping.has_cp_helix()
            and not is_disagg_enabled(cache_transceiver_config))


def _validate_v2_mamba_block_reuse_without_rebalance(
        kv_cache_config: KvCacheConfig) -> None:
    """Reject block reuse with pool rebalancing on the V2 hybrid manager."""
    if (kv_cache_config.enable_block_reuse
            and kv_cache_config.enable_kv_pool_rebalance):
        raise ValueError(
            "V2 Mamba block reuse is not compatible with "
            "enable_kv_pool_rebalance because the rebalancer does not "
            "yet model retained recurrent-state snapshots.")


def _require_kda_2fp4_support(
        manager_cls: type | None) -> Callable[..., dict[str, bool]]:
    """Return the manager's replay option resolver or reject unsupported 2FP4 replay."""
    get_options = getattr(manager_cls, "kda_2fp4_replay_options", None)
    if get_options is None or not getattr(manager_cls,
                                          "supports_kda_2fp4_replay", False):
        raise ValueError("KDA 2FP4 replay requires a Kimi KDA model "
                         "(Kimi K3 or GLM-5.3-Flash).")
    return get_options


def get_kv_cache_manager_cls(
        model_config: ModelConfig,
        kv_cache_config: KvCacheConfig,
        is_disagg: bool = False,
        cache_transceiver_config: Optional[CacheTransceiverConfig] = None,
        model_declares_manager: bool = False):
    """Resolve the concrete KV cache manager class for ``model_config``.

    For hybrid mamba models the choice between
    ``MambaHybridCacheManagerV2`` and compatibility managers is made here.
    The V2 class comes from ``modeling_v2_target``, the registered model class,
    or the Modeling V2 routing registry, with sparse-hybrid routes resolved
    through ``resolve_sparse_attn_kv_cache_manager``. Callers that don't care
    about disagg can omit ``is_disagg`` and get the unified-pool default.

    Model loading resolves ``use_kv_cache_manager_v2="auto"`` to V2 for
    supported hybrid Mamba models. An explicit ``False`` selects a
    compatibility manager. In disaggregated serving, V2 additionally requires
    the Python transceiver with the NIXL backend. Unsupported V2 routes fail
    rather than falling back to a different manager.

    Env-var overrides:
      * ``TRTLLM_USE_PY_MAMBA=1``  — Mixed manager in aggregated serving.
      * ``TLLM_MAMBA_MANAGER_PREFERENCE`` — explicit manager preference.
    """
    config = model_config.pretrained_config
    family_cls = resolve_recurrent_kv_cache_manager_cls(model_config)
    if family_cls is not None:
        # A missing declaration counts no recurrent layer, which the routes
        # below take for a model without recurrent layers.
        if (model_config.get_num_mamba_layers() == 0
                and not declares_recurrent_state(model_config)):
            architectures = getattr(config, 'architectures', None)
            _, declaring_cls, _ = _resolve_target_or_model_hook(
                model_config, 'get_recurrent_kv_cache_manager_cls')
            if declaring_cls is None:
                raise ValueError(
                    f"{family_cls.__name__} is declared for this config "
                    f"(architectures={architectures!r}), but no recurrent "
                    "state is declared. Declare it with "
                    "@recurrent_state_specs beside "
                    "@recurrent_kv_cache_managers.")
            raise ValueError(
                f"{family_cls.__name__} is declared by "
                f"{declaring_cls.__name__} for this hybrid Mamba / "
                f"linear-attention config, but {declaring_cls.__name__} "
                f"declares no recurrent state (architectures={architectures!r}). "
                "A model class declares it with get_recurrent_state_spec.")
    elif declares_recurrent_state(model_config):
        architectures = getattr(config, 'architectures', None)
        _, declaring_cls, _ = _resolve_target_or_model_hook(
            model_config,
            'get_recurrent_state_spec',
            quant_config=getattr(model_config, 'quant_config', None))
        if declaring_cls is None:
            raise ValueError(
                "Recurrent state is declared for this config "
                f"(architectures={architectures!r}), but no recurrent cache "
                "manager is declared. Declare it with "
                "@recurrent_kv_cache_managers beside @recurrent_state_specs.")
        raise ValueError(
            f"{declaring_cls.__name__} declares recurrent state for this "
            f"config (architectures={architectures!r}), but declares no "
            "recurrent cache manager. A model class declares it with "
            "get_recurrent_kv_cache_manager_cls, beside "
            "get_recurrent_state_spec.")
    if kv_cache_config.mamba_state_config.kda_2fp4_replay:
        _require_kda_2fp4_support(family_cls)
    sparse_attn_config = model_config.sparse_attention_config
    # An algorithm that keeps the dense KV cache, such as Skip Softmax, takes
    # the dense manager selection, including the V2 requirement for variable
    # per-layer KV geometry.
    uses_sparse_kv_cache_manager = (
        sparse_attn_config is not None
        and not getattr(sparse_attn_config, "uses_dense_kv_cache", False))
    quant_config = getattr(model_config, "quant_config", None)
    if (sparse_attn_config is None and is_mla(config)
            and quant_config is not None
            and quant_config.quant_mode.has_fp4_kv_cache()):
        if kv_cache_config.use_kv_cache_manager_v2 is False:
            raise ValueError("FP4 MLA requires use_kv_cache_manager_v2=True.")
        if model_config.attn_backend != "TRTLLM":
            raise ValueError("FP4 MLA requires the TRTLLM attention backend.")
        has_recurrent_layers = (family_cls is not None
                                and model_config.get_num_mamba_layers() > 0)
        if is_disagg:
            # Only the Python NIXL transceiver moves the V2 FP4 MLA roles.
            _require_python_nixl("FP4 MLA", cache_transceiver_config,
                                 family_cls if has_recurrent_layers else None)
        if has_recurrent_layers:
            # A family manager that runs the FP4 MLA layout hooks keeps the
            # layout with the recurrent-state lifecycle and its replay caches,
            # and its disaggregation declarations cover both the MLA and the
            # recurrent-state roles.
            if not issubclass(family_cls, Fp4MlaLayoutHooks):
                raise ValueError(
                    "An NVFP4 MLA KV cache is not supported for this hybrid "
                    f"linear-attention model: {family_cls.__name__} does not "
                    "compose the FP4 MLA cache layout (model_type="
                    f"{getattr(config, 'model_type', None)!r}).")
            _validate_v2_mamba_block_reuse_without_rebalance(kv_cache_config)
            return family_cls
        from ..attention.backends.fp4_mla.cache_manager import \
            Fp4MlaKVCacheManagerV2

        return Fp4MlaKVCacheManagerV2
    use_v2 = kv_cache_config.use_kv_cache_manager_v2 is True
    if family_cls is not None:
        # Degenerate case: model is flagged as hybrid but the config has zero
        # mamba layers. Fall through to the standard non-hybrid routes.
        if model_config.get_num_mamba_layers() == 0:
            if uses_sparse_kv_cache_manager:
                non_hybrid_cls = resolve_sparse_attn_kv_cache_manager(
                    sparse_attn_config, use_kv_cache_manager_v2=use_v2)
                logger.info("Hybrid linear model has 0 mamba layers; using "
                            "KV cache manager without mamba caching")
                return non_hybrid_cls
            logger.info("Hybrid linear model has 0 mamba layers; using "
                        "KV cache manager without mamba caching")
            return _non_hybrid_kv_cache_manager_cls(model_config,
                                                    kv_cache_config)

        manager_cls = family_cls
        if uses_sparse_kv_cache_manager:
            manager_cls = resolve_sparse_attn_kv_cache_manager(
                sparse_attn_config,
                use_kv_cache_manager_v2=use_v2,
                hybrid_manager_cls=family_cls,
                model_declares_manager=model_declares_manager,
            )

        state_config = kv_cache_config.mamba_state_config
        has_additional_snapshots = bool(
            state_config.additional_snapshot_offsets_from_start
            or state_config.additional_snapshot_offsets_from_end)
        if has_additional_snapshots and not use_v2:
            raise ValueError("Mamba additional snapshot offsets require "
                             "use_kv_cache_manager_v2=True; V1 supports only "
                             "periodic_snapshot_interval.")

        # A confidence-scheduled CUDA graph pads with a second dummy request.
        # Only the V2 hybrid managers reserve a recurrent-state slot for it; a
        # V1 manager would give it a real request's state block.
        if not use_v2 and getattr(model_config.spec_config,
                                  "enable_confidence_scheduling", False):
            raise ValueError("DSpark confidence scheduling with hybrid Mamba / "
                             "linear-attention models requires "
                             "kv_cache_config.use_kv_cache_manager_v2=True.")

        requires_v2, v2_owner_cls = resolve_requires_kv_cache_manager_v2(
            model_config)
        if requires_v2:
            # Reject settings that would select a non-V2 manager.
            model_name = (v2_owner_cls.__name__
                          if v2_owner_cls is not None else family_cls.__name__)
            if use_py_mamba_cache_manager() or os.environ.get(
                    'TLLM_MAMBA_MANAGER_PREFERENCE'):
                raise ValueError(
                    f"{model_name} supports only KV cache manager V2; unset "
                    "TRTLLM_USE_PY_MAMBA / TLLM_MAMBA_MANAGER_PREFERENCE.")
            if is_disagg:
                # Only the Python NIXL transceiver moves the V2 state.
                _require_python_nixl(f"{model_name} with KV cache manager V2",
                                     cache_transceiver_config, family_cls)
            if not use_v2:
                raise ValueError(
                    f"{model_name} requires KV cache manager V2. Leave "
                    "kv_cache_config.use_kv_cache_manager_v2='auto' or set it "
                    "to True.")
            # V2-only families also enforce the shared hybrid cache constraints.
            _validate_v2_mamba_block_reuse_without_rebalance(kv_cache_config)
            return manager_cls

        # Helix x speculation bookkeeping (per-token verify groups on the
        # superblock ledger, py_helix_decode_group_index advancement) exists
        # only in KVCacheManagerV2. The V1-family hybrid managers account
        # helix decode one token per iteration and have no helix-x-spec
        # path, so selecting V1 would run silently wrong.
        if (model_config.mapping is not None
                and model_config.mapping.has_cp_helix()
                and model_config.spec_config is not None and not use_v2):
            raise ValueError(
                "Helix with speculative decoding requires "
                "kv_cache_config.use_kv_cache_manager_v2=True; the V1-family "
                "hybrid managers do not implement per-token verify-group "
                "bookkeeping.")

        # Kimi uses KimiK3HybridCacheManager with or without reuse when
        # use_kv_cache_manager_v2=True, the KvCacheConfig default. V1 can
        # be selected explicitly or resolved from "auto". Aggregated V1
        # uses Mixed without reuse and the C++ hybrid manager with reuse.
        # Disaggregated serving requires Python NIXL below. The Python
        # transceiver rejects a V1 manager at creation.
        if is_kimi_linear(config) and not use_v2 and not is_disagg:
            if kv_cache_config.enable_block_reuse:
                logger.info(
                    "Using CppMambaHybridCacheManager for Kimi K3 hybrid "
                    "model (block reuse enabled)")
                return CppMambaHybridCacheManager
            logger.info(
                "Using MixedMambaHybridCacheManager for Kimi K3 hybrid model")
            return MixedMambaHybridCacheManager

        # Skip Softmax only changes attention kernels. Hybrid models still
        # need a Mamba-capable cache manager for recurrent state.
        if is_disagg:
            backend, runtime = _resolve_disagg_transceiver_route(
                cache_transceiver_config)
            _validate_recurrent_transfer(family_cls, backend, runtime)
            if use_v2:
                if runtime != "PYTHON" or backend != "NIXL":
                    raise ValueError(
                        "KV cache manager V2 for hybrid Mamba disaggregated "
                        "serving requires transceiver_runtime='PYTHON' with "
                        "backend='NIXL'.")
            else:
                if (kv_cache_config.enable_block_reuse and runtime == "PYTHON"):
                    raise ValueError(
                        "Hybrid Mamba disaggregated serving with block reuse "
                        "and transceiver_runtime='PYTHON' requires "
                        "use_kv_cache_manager_v2=True.")
                if kv_cache_config.enable_block_reuse:
                    return CppMambaHybridCacheManager
                if runtime == "PYTHON" and backend == "NIXL":
                    logger.info("Python transceiver detected; using "
                                "MixedMambaHybridCacheManager for hybrid model")
                    return MixedMambaHybridCacheManager
                return CppMambaHybridCacheManager

        if use_py_mamba_cache_manager() and not is_disagg:
            if use_v2:
                raise ValueError(
                    "TRTLLM_USE_PY_MAMBA=1 conflicts with explicit "
                    "use_kv_cache_manager_v2=True.")
            if kv_cache_config.enable_block_reuse:
                raise ValueError(
                    "TRTLLM_USE_PY_MAMBA=1 forces "
                    "MixedMambaHybridCacheManager, which does not support "
                    "block reuse. Disable block reuse or unset "
                    "TRTLLM_USE_PY_MAMBA to use the configured cache manager.")
            logger.info(
                "Using MixedMambaHybridCacheManager for hybrid mamba model")
            return MixedMambaHybridCacheManager
        env_override = os.environ.get('TLLM_MAMBA_MANAGER_PREFERENCE', None)
        if env_override is not None:
            env_override = env_override.upper()
            if env_override == 'MIXED':
                if use_v2:
                    raise ValueError(
                        "TLLM_MAMBA_MANAGER_PREFERENCE=MIXED conflicts with "
                        "explicit use_kv_cache_manager_v2=True.")
                if kv_cache_config.enable_block_reuse:
                    raise ValueError(
                        "TLLM_MAMBA_MANAGER_PREFERENCE=MIXED forces "
                        "MixedMambaHybridCacheManager, which does not support "
                        "block reuse. Disable block reuse, use the CPP "
                        "preference, or explicitly enable KV cache manager "
                        "V2.")
                logger.warning(
                    "Environment variable TLLM_MAMBA_MANAGER_PREFERENCE=MIXED "
                    "overrides the default Mamba cache manager to "
                    "MixedMambaHybridCacheManager.")
                return MixedMambaHybridCacheManager
            if env_override == 'CPP':
                if use_v2:
                    raise ValueError(
                        "TLLM_MAMBA_MANAGER_PREFERENCE=CPP conflicts with "
                        "explicit use_kv_cache_manager_v2=True.")
                logger.warning(
                    "Environment variable TLLM_MAMBA_MANAGER_PREFERENCE=CPP "
                    "overrides the default Mamba cache manager to "
                    "CppMambaHybridCacheManager.")
                return CppMambaHybridCacheManager
            logger.warning(
                f"Unrecognized value for TLLM_MAMBA_MANAGER_PREFERENCE: {env_override}. "
                "Expected 'CPP' or 'MIXED'. Using the configured "
                "KV cache manager default.")

        if not use_v2:
            return CppMambaHybridCacheManager

        _validate_v2_mamba_block_reuse_without_rebalance(kv_cache_config)
        return manager_cls
    elif uses_sparse_kv_cache_manager:
        return resolve_sparse_attn_kv_cache_manager(
            sparse_attn_config, use_kv_cache_manager_v2=use_v2)
    else:
        return _non_hybrid_kv_cache_manager_cls(model_config, kv_cache_config)


def model_declared_kv_cache_manager_cls(model: object,
                                        resolved_cls: type) -> type:
    """The KV cache manager class to build for ``model``'s own KV cache.

    ``resolved_cls`` is the class the engine resolved and validated for the
    model. A model may declare a subclass of it
    (``RuntimeHooks.kv_cache_manager_cls``), which is then built instead; any
    other declared class is rejected.
    """
    declared_cls = runtime_hooks_of(model).kv_cache_manager_cls
    if declared_cls is None:
        return resolved_cls
    if not (isinstance(declared_cls, type)
            and issubclass(declared_cls, resolved_cls)):
        declared_name = getattr(declared_cls, "__qualname__",
                                repr(declared_cls))
        raise ValueError(
            f"{type(model).__name__} declares the KV cache manager class "
            f"{declared_name} (RuntimeHooks.kv_cache_manager_cls), which is "
            f"not a subclass of {resolved_cls.__qualname__}, the class the "
            "engine resolved for this model and configuration.")
    logger.info_once(
        f"Using the model-declared KV cache manager "
        f"{declared_cls.__qualname__} (a subclass of "
        f"{resolved_cls.__qualname__})",
        key=f"model_declared_kv_cache_manager_{declared_cls.__qualname__}")
    return declared_cls


# --- KV cache cost model ------------------------------------------------------
#
# KVCacheManager.get_cache_size_per_token may return either an ``int``
# (legacy proportional model ``bytes = slope * tokens``) or an affine
# ``(slope, intercept)`` tuple (CppMambaHybridCacheManager, where mamba
# state introduces a per-batch fixed cost). CacheCost normalizes the combined
# shape so the rest of the file does plain attribute access and method calls
# instead of branching on type. Managers are responsible for including any
# pool-specific alignment or capacity headroom in the returned cost.


@dataclasses.dataclass(frozen=True)
class CacheCost:
    """Affine KV cache budget: ``bytes = slope * tokens + intercept``.

    The legacy proportional case is just ``intercept = 0``.

    ``bytes_per_request`` is an optional estimate of the slope-funded
    per-request spend (``get_cache_bytes_per_request``): the worst-case bytes
    one request pins beyond what the intercept already reserves. It refines
    how the target/draft budget split weighs the two managers.
    ``quota_per_request`` is the optional allocator quota one request makes
    the manager insist on (``get_cache_quota_per_request``), which floors and
    caps the draft share. Neither is part of the affine cost model, so
    arithmetic (``__add__``) drops them.
    """
    slope: int
    intercept: int = 0
    bytes_per_request: Optional[int] = None
    quota_per_request: Optional[int] = None

    @classmethod
    def from_raw(cls, raw) -> "CacheCost":
        """Wrap an int / tuple / CacheCost result uniformly."""
        if isinstance(raw, CacheCost):
            return raw
        if isinstance(raw, tuple):
            slope, intercept = raw
            return cls(slope=int(slope), intercept=int(intercept))
        return cls(slope=int(raw))

    def __add__(self, other: "CacheCost") -> "CacheCost":
        if not isinstance(other, CacheCost):
            return NotImplemented
        return CacheCost(slope=self.slope + other.slope,
                         intercept=self.intercept + other.intercept)

    def __str__(self) -> str:
        text = f"{self.slope} bytes/token"
        if self.intercept != 0:
            text += f" + {self.intercept} bytes fixed cost"
        if self.bytes_per_request is not None:
            text += f", {self.bytes_per_request} bytes/request"
        if self.quota_per_request is not None:
            text += f", {self.quota_per_request} quota bytes/request"
        return text

    def tokens_for_budget(self, budget: int) -> int:
        """Memory budget -> max tokens. Clamps a negative result to 0."""
        if self.slope <= 0:
            return 0
        tokens = max((budget - self.intercept) // self.slope, 0)
        return tokens

    def bytes_for_tokens(self, tokens: int) -> int:
        """Token count -> memory bytes."""
        return self.slope * tokens + self.intercept


def _resolve_attention_backend(model_config: ModelConfig) -> type:
    """Resolve the attention backend class for whole-model workspace queries."""
    from ..attention.backends.utils import get_attention_backend

    return (resolve_attention_backend_cls(model_config)
            or get_attention_backend(model_config.attn_backend))


def get_attention_workspace_bytes_per_token(model_config, mapping) -> int:
    """Per-token workspace headroom the model's selected attention backend declares.

    The KV-cache profiling forward under-measures any attention workspace sized by a runtime quantity it
    does not drive to its serving maximum (e.g. ``total_kv_len``, inflated by KV reuse). Backends declare
    such a buffer via ``AttentionBackend.runtime_workspace_bytes_per_token``; this resolves the model's
    backend and returns its rate. A backend that stages no such buffer inherits the default 0, so no
    workspace is reserved and no admission cap is installed for it. See ``ATTENTION_DEVELOPER_GUIDE.md``
    §2.3.
    """
    # Resolved without ``sparse_params``: those are per-layer, while this workspace is one buffer shared
    # across every attention layer, so the declaration is a whole-model question. The sparse backends all
    # derive from the dense class and inherit its declaration, which reads the sparse gate off model_config.
    return _resolve_attention_backend(
        model_config).runtime_workspace_bytes_per_token(model_config, mapping)


def get_attention_workspace_is_chunked_prefill_bounded(model_config) -> bool:
    """Whether chunked prefill bounds the selected backend's runtime workspace."""
    return _resolve_attention_backend(
        model_config).runtime_workspace_is_chunked_prefill_bounded(model_config)


def get_attention_workspace_min_tokens(
        model_config: ModelConfig, mapping: Mapping, *, max_num_tokens: int,
        runtime_features: AttentionRuntimeFeatures) -> int:
    """Minimum staging capacity declared by the model's selected backend."""
    return _resolve_attention_backend(
        model_config).runtime_workspace_min_tokens(
            model_config,
            mapping,
            max_num_tokens=max_num_tokens,
            runtime_features=runtime_features)


def get_attention_workspace_fixed_bytes(model_config, mapping,
                                        **capacities) -> int:
    """Capacity-sized reserve declared by the model's selected backend."""
    return _resolve_attention_backend(
        model_config).runtime_workspace_fixed_bytes(model_config, mapping,
                                                    **capacities)


def get_attention_workspace_profiled_tokens(model_config: ModelConfig, *,
                                            profiled_prompt_len: int,
                                            max_num_tokens: int,
                                            max_batch_size: int) -> int:
    """Staging actually executed by the selected backend during profiling."""
    return _resolve_attention_backend(
        model_config).runtime_workspace_profiled_tokens(
            model_config,
            profiled_prompt_len=profiled_prompt_len,
            max_num_tokens=max_num_tokens,
            max_batch_size=max_batch_size)


def get_overlap_headroom_penalty_workspace_bytes(
        max_num_sequences: int, num_sequences_without_headroom: int,
        max_beam_width: int, vocab_size: Optional[int]) -> int:
    """Bytes the overlap headroom adds to the sampler's penalty workspace.

    ``PenaltyStore`` allocates its vocab-sized occurrence workspace -- int32
    ``counts_cuda`` with one row per beam of every seat, plus the bool
    ``presence_prefix_cuda`` with one row per seat -- only when the first
    penalized request arrives. That is after the KV cache has taken its share of
    free memory, and the profiling requests carry no penalties, so the
    estimation never measures it. The seats a configuration has without the
    overlap headroom come out of the ``free_gpu_memory_fraction`` slack, as they
    always have. The extra seats the headroom adds are reserved here instead.

    ``max_num_sequences`` and ``max_beam_width`` are the ``PenaltyStore``'s own
    dimensions; ``num_sequences_without_headroom`` is the seat pool the same
    configuration gets with the headroom off. Returns 0 when the store has no
    extra seats or when the vocabulary size is unknown.
    """
    extra_seats = max_num_sequences - num_sequences_without_headroom
    if extra_seats <= 0 or not vocab_size:
        return 0
    counts_bytes = extra_seats * max_beam_width * vocab_size * torch.int32.itemsize
    presence_prefix_bytes = extra_seats * vocab_size * torch.bool.itemsize
    return counts_bytes + presence_prefix_bytes


def get_penalty_store(sampler) -> Optional[PenaltyStore]:
    """Return the sampler's ``PenaltyStore``, or None if it does not own one."""
    penalty_handler = getattr(sampler, "_penalty_handler", None)
    store = getattr(penalty_handler, "store", None)
    return store if isinstance(store, PenaltyStore) else None


def get_mla_context_workspace_kv_len_cap(
        kv_cache_config,
        max_batch_size,
        max_num_tokens,
        max_seq_len,
        enable_chunked_prefill,
        workspace_is_chunked_prefill_bounded=True,
        chunked_workspace_profiled=True,
        require_chunked_workspace_profile=True):
    """Max summed attended-KV length covered by the context-MLA workspace reserve.

    KV-cache reuse can grow this workspace beyond the fresh-prefill profiling
    floor. Chunked prefill normally prevents that by staging one bounded KV
    chunk per launch. An implementation that consumes the complete attended
    prefix sets ``workspace_is_chunked_prefill_bounded=False`` and receives the
    same reservation and scheduler admission protection as cache reuse. A
    bounded chunk must also be exercised by profiling before dropping its
    reservation (``chunked_workspace_profiled``) when
    ``require_chunked_workspace_profile`` is enabled. Older hardware keeps
    the existing backend-declared reserve policy without this new requirement.

    Otherwise the default (no override) is the never-stall worst case ``min(max_batch_size, max_num_tokens)
    * max_seq_len``: at most that many context requests run in a step, each attending at most ``max_seq_len``
    KV, so reserving for it never defers a request. An explicit ``fp8_context_mla_kv_len_cap`` override
    reserves less workspace (freeing KV pool) and lets the scheduler defer over-cap requests; it is floored
    at ``max_seq_len`` and capped at the worst case. The reserve still covers the workspace floor of
    ``get_mla_context_workspace_reserve``, while the admission cap never exceeds this value.
    """
    workspace_can_exceed_profile = (
        kv_cache_config.enable_block_reuse and not enable_chunked_prefill) or (
            enable_chunked_prefill and
            (not workspace_is_chunked_prefill_bounded or
             (require_chunked_workspace_profile
              and not chunked_workspace_profiled)))
    if not workspace_can_exceed_profile:
        return None
    return _resolve_mla_context_workspace_kv_len_cap(
        max_batch_size, max_num_tokens, max_seq_len,
        kv_cache_config.fp8_context_mla_kv_len_cap)


def _resolve_mla_context_workspace_kv_len_cap(max_batch_size: int,
                                              max_num_tokens: int,
                                              max_seq_len: int,
                                              override: Optional[int]) -> int:
    worst_case = min(max_batch_size, max_num_tokens) * max_seq_len
    if override is None:
        return worst_case
    return min(max(int(override), max_seq_len), worst_case)


def get_indexer_mqa_logits_workspace_reserve(kv_cache_memory: int,
                                             workspace_memory: int) -> int:
    """Bytes to carve out of the KV cache budget for the Indexer MQA-logits tile.

    The profiling forward does not reach the largest logits tile the runtime can
    allocate (fresh-prefill dummies attend only their own tokens), so reserve the
    full reachable tile. Returns 0 if either input is non-positive, and raises if
    the tile would leave no KV cache budget.
    """
    if kv_cache_memory <= 0 or workspace_memory <= 0:
        return 0
    if workspace_memory >= kv_cache_memory:
        raise ResourceError(
            f"The DeepSeek-V4 Indexer MQA-logits workspace ({workspace_memory} bytes) "
            f"needs the whole KV cache budget ({kv_cache_memory} bytes). Lower "
            "TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET or max_num_tokens, or raise "
            "kv_cache_config.free_gpu_memory_fraction.")
    return workspace_memory


def get_mla_context_workspace_reserve(
    budget_bytes: int,
    k_bytes_per_token: int,
    w_bytes_per_token: int,
    kv_len_cap: Optional[int],
    *,
    fixed_bytes: int,
    min_workspace_tokens: int = 0,
    profiled_workspace_tokens: int = 0,
) -> tuple[float, Optional[int]]:
    """Reserve FP8 context-MLA staging bytes and return the covered token count.

    Split only the budget beyond ``fixed_bytes`` (``CacheCost.intercept``) between
    KV tokens and workspace: ``(budget - fixed) * w / (k + w)``, capped at
    ``w * kv_len_cap``. The workspace floor of ``min_workspace_tokens`` takes
    precedence over that split, less the ``profiled_workspace_tokens`` of staging
    that the measured peak already holds. Raise if the fixed cost or floor leaves
    no variable KV budget, before allocating the pool. The chunked floor is controlled by
    ``max_num_tokens``.

    The admission cap is ``min(kv_len_cap, max(min_workspace_tokens, reserve / w))``,
    so it never exceeds ``kv_len_cap``. This accounts only for FP8 staging;
    separate BF16 full-gather buffers are not charged here. Return ``(0, None)``
    when the budget, ``k``, ``w`` or ``kv_len_cap`` is not positive.

    Args:
        budget_bytes: KV-cache memory budget in bytes.
        k_bytes_per_token: Variable KV-cache cost per token.
        w_bytes_per_token: Backend staging cost per token.
        kv_len_cap: Requested maximum summed attended KV length.
        fixed_bytes: Token-independent KV-cache cost.
        min_workspace_tokens: Minimum staging capacity declared by the backend.
        profiled_workspace_tokens: Staging tokens already priced into profiling.

    Returns:
        Extra staging bytes and the covered admission cap, or (0, None) for
        non-positive budget, rate, or admission-cap inputs.

    Raises:
        ResourceError: The fixed cost or workspace floor leaves no variable KV-cache budget.
    """
    if not (budget_bytes > 0 and k_bytes_per_token > 0 and w_bytes_per_token > 0
            and kv_len_cap and kv_len_cap > 0):
        return 0, None
    token_budget_bytes = budget_bytes - fixed_bytes
    minimum_reserve = w_bytes_per_token * max(
        0, min_workspace_tokens - profiled_workspace_tokens)
    if token_budget_bytes <= minimum_reserve:
        if minimum_reserve == 0:
            raise ResourceError(
                "The fixed KV cache cost leaves no variable KV cache budget: "
                f"{budget_bytes} bytes of KV cache budget less {fixed_bytes} bytes of fixed cost "
                f"leave {token_budget_bytes} bytes. Raise "
                "kv_cache_config.free_gpu_memory_fraction or lower max_batch_size."
            )
        raise ResourceError(
            "The context-MLA workspace floor leaves no variable KV cache budget: "
            f"{budget_bytes} bytes of KV cache budget less {fixed_bytes} bytes of fixed cost "
            f"leave {token_budget_bytes} bytes, and the floor of {min_workspace_tokens} tokens "
            f"from max_num_tokens at {w_bytes_per_token} bytes/token needs {minimum_reserve} "
            f"of them (the profiling forward staged {profiled_workspace_tokens} tokens). Raise "
            "kv_cache_config.free_gpu_memory_fraction, lower max_batch_size to reduce "
            "fixed KV cost, or lower max_num_tokens.")
    reserve = max(
        minimum_reserve,
        min(
            w_bytes_per_token * kv_len_cap, token_budget_bytes *
            w_bytes_per_token / (k_bytes_per_token + w_bytes_per_token)))
    return reserve, min(
        kv_len_cap, max(min_workspace_tokens, int(reserve / w_bytes_per_token)))


def _any_rank_failed(failed: bool, mapping: Mapping) -> bool:
    """Whether ``failed`` holds on any rank; every rank gets the same answer."""
    if mapping.world_size > 1:
        return bool(
            Distributed.get(mapping).allreduce(int(failed), op=ReduceOp.MAX))
    return failed


def _normalize_attention_windows(
    max_attention_window: List[Optional[int]],
    max_seq_len: int,
) -> Optional[List[int]]:
    normalized = [
        max_seq_len if window is None else min(max_seq_len, window)
        for window in max_attention_window
    ]
    if all(window == max_seq_len for window in normalized):
        return None
    if len(set(normalized)) == 1:
        return [normalized[0]]
    return normalized


def _derive_layer_type_attention_windows(
    config: object,
    max_seq_len: int,
) -> Optional[List[int]]:
    """Per-layer attention windows for a mixed sliding/full-attention config.

    Returns one window per decoder layer, in global model layer order
    (sliding layers get the model's ``sliding_window``, full-attention layers
    ``max_seq_len``), or ``None`` when the schedule is uniform and the
    single-window default is already right. Layer types that
    ``get_layer_attention_window`` does not recognize as sliding are treated
    as full attention.
    """
    num_layers = getattr(config, "num_hidden_layers", None)
    if not isinstance(num_layers, int) or num_layers <= 0:
        return None
    if not getattr(config, "layer_types", None):
        return None
    try:
        windows = [
            get_layer_attention_window(config, layer_idx)
            for layer_idx in range(num_layers)
        ]
    except (NotImplementedError, ValueError) as error:
        logger.warning(
            "Unable to derive per-layer attention windows from layer_types "
            f"({error}); falling back to the single-window default.")
        return None
    resolved = _normalize_attention_windows(
        [max_seq_len if window is None else window for window in windows],
        max_seq_len)
    if resolved is None or not uses_vswa_kv_cache_layout(resolved):
        # A schedule with <2 distinct positive windows can't select a VSWA
        # (multi-pool) layout, so a derived vector would only reshape the single
        # shared pool. Leave it to the single-window default.
        return None
    return resolved


def _derive_v2_layer_type_attention_windows(
    kv_cache_config: KvCacheConfig,
    kv_cache_manager_cls: type,
    model_config: ModelConfig,
    max_seq_len: int,
) -> Optional[List[int]]:
    """Per-layer windows a KVCacheManagerV2 for `model_config` is built with.

    Shared by the static per-token cost model
    (`KvCacheCreator._per_manager_cache_cost`) and `_create_kv_cache_manager`,
    so the budget split sizes a manager from the same windows the manager
    receives. Returns `None`, leaving `kv_cache_config` as is, when the user
    supplied `max_attention_window`, for any class other than KVCacheManagerV2
    (KVCacheManager keeps the single-window default), when
    `_derive_layer_type_attention_windows` has nothing to derive, for hybrid
    linear-attention configs (their attention layers are interleaved with
    recurrent layers, and the static cost model indexes a window list by
    attention-layer position while the manager indexes it by global layer id,
    so the two would read a per-layer list differently), and when a
    user-supplied `pool_ratio` does not carry one entry per derived layer
    group (the manager would reject that arity at construction; a warning
    names the fix and the configuration keeps the single pool it was written
    for).
    """
    if kv_cache_config.max_attention_window is not None:
        return None
    if not (isinstance(kv_cache_manager_cls, type)
            and issubclass(kv_cache_manager_cls, KVCacheManagerV2)):
        return None
    config = model_config.pretrained_config
    layer_specs = _get_kv_cache_layer_specs(model_config)
    if layer_specs and any(spec.attention_window is not None
                           for spec in layer_specs):
        derived_windows = _normalize_attention_windows(
            [spec.attention_window for spec in layer_specs], max_seq_len)
        if derived_windows is not None and not uses_vswa_kv_cache_layout(
                derived_windows):
            derived_windows = None
    else:
        derived_windows = _derive_layer_type_attention_windows(
            config, max_seq_len)
    if derived_windows is None:
        return None
    if declares_recurrent_state(model_config):
        return None
    pool_ratio = kv_cache_config.pool_ratio
    num_layer_groups = len(set(derived_windows))
    if pool_ratio is not None and len(pool_ratio) != num_layer_groups:
        logger.warning_once(
            f"kv_cache_config.pool_ratio has {len(pool_ratio)} entries, but the "
            "per-layer attention windows derived from layer_types form "
            f"{num_layer_groups} layer groups; keeping the single-window "
            "default. Provide one pool_ratio entry per layer group to size the "
            "sliding-window and full-attention pools separately, or set "
            "max_attention_window explicitly.",
            key="derived_attention_windows_pool_ratio_arity")
        return None
    return derived_windows


def _kv_cache_dtype(
        quant_config: Optional[QuantConfig],
        fallback_dtype: torch.dtype) -> tensorrt_llm.bindings.DataType:
    if quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache():
        return tensorrt_llm.bindings.DataType.FP8
    if quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache():
        return tensorrt_llm.bindings.DataType.NVFP4
    return str_dtype_to_binding(torch_dtype_to_str(fallback_dtype))


def _get_num_storage_pool_groups(layer_specs: Sequence[KVCacheLayerSpec],
                                 tokens_per_block: int) -> int:
    """Count the pool groups KVCacheManagerV2 creates for explicit layer specs.

    Mirrors the grouping key of ``createStorageConfig``: a life cycle is a
    distinct (window, sink blocks, reuse policy), its slot sizes are the sizes
    of its coalesced buffers in descending order, and life cycles with the same
    (reuse policy, slot sizes) share one pool group.
    """
    scale_roles = (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE)
    nvfp4 = tensorrt_llm.bindings.DataType.NVFP4
    life_cycles: dict[tuple, dict[tuple[int, int], int]] = {}
    for layer in layer_specs:
        life_cycle = (layer.sliding_window_size,
                      ceil_div(layer.num_sink_tokens or 0,
                               tokens_per_block), layer.reuse_policy)
        coalesced = life_cycles.setdefault(life_cycle, {})
        for role in layer.buffer_roles:
            group = 1 + int(role in scale_roles) if layer.dtype == nvfp4 else 0
            key = (group, layer.bytes_per_token(role) * tokens_per_block)
            coalesced[key] = coalesced.get(key, 0) + 1
    return len({(life_cycle[2],
                 tuple(
                     sorted((size * count
                             for (_, size), count in coalesced.items()),
                            reverse=True)))
                for life_cycle, coalesced in life_cycles.items()})


def _get_num_pool_groups_for_estimation(
    model_config: ModelConfig,
    max_seq_len: int,
    kv_cache_config: KvCacheConfig,
) -> int:
    """Estimate pool groups for the temporary V2 profiling manager.

    Hybrid recurrent/attention models also retain their distinct layer types
    when automatic window derivation does not apply.
    """
    config = model_config.pretrained_config
    attention_windows = kv_cache_config.max_attention_window
    if attention_windows is None and _has_variable_kv_cache_geometry(
            model_config):
        attention_windows = _derive_v2_layer_type_attention_windows(
            kv_cache_config, KVCacheManagerV2, model_config, max_seq_len)
    if attention_windows is not None and not declares_recurrent_state(
            model_config):
        normalized_windows = _normalize_attention_windows(
            attention_windows, max_seq_len)
        return 1 if normalized_windows is None else len(set(normalized_windows))

    layer_types = getattr(config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        # Without distinct storage windows, sliding/full computation and
        # different page geometries do not create separate window groups.
        pool_types = set()
        for layer_type in layer_types:
            if attention_windows is None and (
                    _is_sliding_attention_layer(layer_type)
                    or getattr(layer_type, "name",
                               str(layer_type)).lower() == "full_attention"):
                layer_type = "full_attention"
            pool_types.add(layer_type)
        if len(pool_types) > 1:
            return len(pool_types)

    if attention_windows is not None:
        normalized_windows = _normalize_attention_windows(
            attention_windows, max_seq_len)
        if normalized_windows is not None:
            return len(set(normalized_windows))
    return 1


def draft_config_defines_attention_layout(
    draft_pretrained_config: object, ) -> bool:
    """Return whether the draft HF config explicitly defines its attention layout.

    A ``True`` result makes the draft settings authoritative, including an
    explicit full-attention layout. For example, a config with
    ``use_sliding_window=False`` and ``sliding_window=4096`` returns ``True``:
    its layers should attend to ``max_seq_len`` instead of inheriting the
    target model's window. A config that provides none of
    ``use_sliding_window``, ``sliding_window``, or ``layer_types`` returns
    ``False`` so the legacy uniform-target fallback can be used.
    """
    return (
        getattr(draft_pretrained_config, "use_sliding_window", None) is not None
        or getattr(draft_pretrained_config, "sliding_window", None) is not None
        or bool(getattr(draft_pretrained_config, "layer_types", None)))


def _expand_attention_window_pattern_to_global_layers(
    max_attention_window: Optional[Sequence[int]],
    layer_mask: Sequence[bool],
) -> Optional[List[int]]:
    """Expand an enabled-layer pattern into physical global-layer order."""
    if max_attention_window is None:
        return None

    pattern = list(max_attention_window)
    global_windows = [pattern[0]] * len(layer_mask)
    enabled_layer_offset = 0
    for layer_idx, enabled in enumerate(layer_mask):
        if enabled:
            global_windows[layer_idx] = pattern[enabled_layer_offset %
                                                len(pattern)]
            enabled_layer_offset += 1
    return global_windows


def _derive_draft_max_attention_window(
    kv_cache_config: KvCacheConfig,
    draft_pretrained_config: object,
    max_seq_len: int,
    num_draft_layers: int,
) -> Optional[List[int]]:
    layer_windows = [
        get_layer_attention_window(draft_pretrained_config, layer_idx)
        for layer_idx in range(num_draft_layers)
    ]
    if draft_config_defines_attention_layout(draft_pretrained_config):
        draft_windows = [
            max_seq_len if window is None else window
            for window in layer_windows
        ]
        return _normalize_attention_windows(draft_windows, max_seq_len)

    if not uses_vswa_kv_cache_layout(kv_cache_config.max_attention_window):
        max_attention_window = kv_cache_config.max_attention_window
        if max_attention_window is None:
            return None
        return _normalize_attention_windows(max_attention_window, max_seq_len)

    return None


def _fit_draft_pool_ratio(
        draft_kv_config: KvCacheConfig,
        has_mixed_precision_high_layers: bool = False) -> None:
    """Adapt the target's pool_ratio to a separate one-model draft manager's pools."""
    if draft_kv_config.pool_ratio is None:
        return
    if (draft_kv_config.mixed_precision_kv is not None
            or has_mixed_precision_high_layers):
        # A mixed-precision draft manager has a high pool too; the target's ratio does not fit.
        logger.warning(
            f"kv_cache_config.pool_ratio {draft_kv_config.pool_ratio} sizes the "
            "target KV cache only; the MTP draft KV cache with mixed-precision "
            "high layers sizes its pools automatically.")
        draft_kv_config.pool_ratio = None
    elif (not uses_vswa_kv_cache_layout(draft_kv_config.max_attention_window)
          and len(draft_kv_config.pool_ratio) != 1):
        # pool_ratio describes one manager's layer groups: the target's ratios do not fit the draft.
        logger.info(
            "Normalizing the separate one-model draft KV cache pool_ratio "
            f"from {draft_kv_config.pool_ratio} to [1.0] for its single "
            "layer group.")
        draft_kv_config.pool_ratio = [1.0]


def _draft_kv_opt_ins(hooks) -> dict:
    """The standalone-drafter KV-cache options ``hooks`` opt into, as keyword
    arguments for the draft ``KVCacheManagerV2`` and its sizing classmethods
    (``DRAFT_KV_OPT_IN_KWARGS``). Empty for a model that declares none; its draft
    managers then get no opt-in keyword arguments."""
    return {
        name: True
        for name in DRAFT_KV_OPT_IN_KWARGS if getattr(hooks, name)
    }


def _with_draft_kv_opt_ins(manager_cls, opt_ins, kwargs: dict) -> dict:
    """``kwargs`` plus the draft opt-ins when ``manager_cls`` is a V2 manager,
    which is the only one that takes them; other managers run without."""
    if not opt_ins:
        return kwargs
    if not (isinstance(manager_cls, type)
            and issubclass(manager_cls, KVCacheManagerV2)):
        logger.warning(
            f"The model asks for the draft KV cache options {sorted(opt_ins)}, "
            f"which {getattr(manager_cls, '__name__', manager_cls)} does not "
            "provide; running without them.")
        return kwargs
    return {**kwargs, **opt_ins}


def _mm_encoder_profile_capacity(
        max_tokens_per_item: dict[str, int], max_num_tokens: int,
        batch_size: int) -> tuple[int, int, dict[str, int]]:
    """Return the token and item caps plus the dummy counts that realize the token cap."""
    for modality, cost in max_tokens_per_item.items():
        if not modality:
            raise ValueError("Multimodal modality name cannot be empty")
        if cost <= 0:
            raise ValueError(
                f"Multimodal encoder token counts must be positive; got {cost} for {modality}"
            )
    largest, modality = max(((cost, modality)
                             for modality, cost in max_tokens_per_item.items()
                             if cost <= max_num_tokens),
                            default=(0, ""))
    if not largest:
        return max_num_tokens, batch_size, {}
    count = min(batch_size, max_num_tokens // largest)
    return count * largest, batch_size, {modality: count}


class KvCacheCreator:
    """Groups together logic related to KV cache construction."""

    # Byte budgets that back an offload tier reserved in full at manager
    # construction: the host tier is prefaulted and page-locked, the disk tier
    # is preallocated. Every live manager reserves its own, so these budgets
    # must be divided rather than handed out whole.
    _OFFLOAD_TIER_BUDGET_ATTRS = ("host_cache_size", "disk_cache_size")

    # Paired-reuse protocol flag. ``build_managers`` resolves it once and hands
    # it to both constructors; the managers must not re-derive it.
    _joint_kv_cache_reuse = False
    _cache_transceiver_config: Optional[CacheTransceiverConfig] = None
    _gen_preemption_headroom: int = 0
    _encoder_profile_output: Optional[torch.Tensor] = None
    _encoder_transient_bytes: int = 0
    _profile_sparse_decode = False
    # Whether the model runs decode CUDA graphs; the managers size the graph
    # metadata's buffers only then.
    _enable_cuda_graph = True
    # The model's standalone-drafter KV-cache opt-ins (``_draft_kv_opt_ins``);
    # none without a drafter.
    _draft_kv_opt_ins: types.MappingProxyType = types.MappingProxyType({})

    # This rank's donation (remote_cache_config.donor), started before the
    # estimation so that clients do not wait out the warmup; the final target
    # manager takes it over.
    _remote_donor: Optional["RemoteMemDonor"] = None
    # The donation handed to the final target manager (close_remote_donor).
    _handed_remote_donor: Optional["RemoteMemDonor"] = None

    def __init__(
        self,
        *,
        model_engine: ModelEngine,
        mapping: Mapping,
        net_max_seq_len: int,
        kv_connector_manager: Optional[KvCacheConnectorManager],
        max_num_tokens: int,
        max_beam_width: int,
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        llm_args: TorchLlmArgs,
        speculative_config: SpeculativeConfig,
        sparse_attention_config: SparseAttentionConfig,
        profiling_stage_data: Optional[dict],
        is_disagg: bool,
        execution_stream: Optional[torch.cuda.Stream] = None,
        draft_config: Optional[ModelConfig] = None,
        skip_est: bool = False,
        profile_sparse_decode: bool = False,
        gen_preemption_headroom: int = 0,
        enable_cuda_graph: bool = True,
    ):
        self._model_engine = model_engine
        # Per-creator, applied to the draft manager it builds only; only a
        # speculative engine builds one.
        if speculative_config is not None:
            self._draft_kv_opt_ins = _draft_kv_opt_ins(
                runtime_hooks_of(model_engine.model))
        self._mapping = mapping
        self._kv_cache_config = kv_cache_config
        self._max_kv_tokens_in = self._kv_cache_config.max_tokens
        self._max_gpu_total_bytes_in = self._kv_cache_config.max_gpu_total_bytes
        self._pool_ratio_in = self._kv_cache_config.pool_ratio
        self._avg_seq_len_in = self._kv_cache_config.avg_seq_len
        self._max_num_tokens = max_num_tokens
        self._max_beam_width = max_beam_width
        self._kv_connector_manager = kv_connector_manager
        self._llm_args = llm_args
        self._speculative_config = speculative_config
        self._sparse_attention_config = sparse_attention_config
        self._tokens_per_block = tokens_per_block
        self._max_seq_len = max_seq_len
        # Estimation can shrink _max_seq_len; cache ownership must stay fixed.
        self._unification_max_seq_len = max_seq_len
        self._max_batch_size = max_batch_size
        self._gen_preemption_headroom = gen_preemption_headroom
        self._net_max_seq_len = net_max_seq_len
        self._profile_sparse_decode = profile_sparse_decode
        self._enable_cuda_graph = enable_cuda_graph
        # The decoder warmup builds its own generation dummies.
        self._dummy_reqs = [] if profile_sparse_decode else None
        self._mla_chunked_profile_length: int | None = None
        # Prompt length of the fresh-prefill dummies the profiling forward runs.
        self._profiled_prompt_len = 0
        self._profiling_stage_data = profiling_stage_data
        self._is_disagg = is_disagg
        self._cache_transceiver_config = llm_args.cache_transceiver_config
        self._execution_stream = execution_stream
        self._kv_cache_manager_cls = self._get_model_kv_cache_manager_cls()
        self._is_kv_cache_manager_v2 = issubclass(self._kv_cache_manager_cls,
                                                  KVCacheManagerV2)
        if self._is_agg_helix:
            if not self._is_kv_cache_manager_v2:
                raise ValueError(
                    "Aggregated helix context parallelism requires "
                    f"KVCacheManagerV2, got {self._kv_cache_manager_cls.__name__}: "
                    "only V2 sizes prefill KV in global ledger blocks shared "
                    "by every CP rank. Set "
                    "kv_cache_config.use_kv_cache_manager_v2=True and disable "
                    "features that fall back to V1.")
            # Read from the engine rather than llm_args: an SM-version fallback
            # may have turned chunked prefill off after the args were parsed.
            if not model_engine.attn_runtime_features.chunked_prefill:
                raise ValueError(
                    "Aggregated helix context parallelism requires chunked "
                    "prefill: the context phase gathers cached KV across CP "
                    "ranks only in the chunked-context path. Set "
                    "enable_chunked_prefill=True on a GPU that supports it "
                    "for MLA.")
            quant_config = model_engine.model.model_config.quant_config
            if (quant_config is not None
                    and quant_config.quant_mode.has_fp4_kv_cache()):
                raise ValueError(
                    "Aggregated helix context parallelism does not support an "
                    "FP4 KV cache: FP4 MLA decode computes kv_lens - "
                    "prompt_lens, and aggregated helix decode rows pass the "
                    "global prompt length with rank-local KV lengths. Use a "
                    "BF16 or FP8 KV cache, e.g. kv_cache_config.dtype='fp8'.")
        self._reject_unused_v2_only_fields(mapping, llm_args)
        self._disable_overlap_scheduler = llm_args.disable_overlap_scheduler
        self._draft_config = draft_config
        self._skip_est = skip_est
        # Built once; the estimation build and the real build share it.
        self._cold_page_codec_provider = None
        self._cold_page_codec_provider_built = False
        # Admission cap (tokens of summed context attended-KV) that the fp8 context-MLA workspace reservation
        # covers, computed in configure_kv_cache_capacity and carried to the KV manager so the scheduler
        # reads it directly instead of re-deriving it from pool layout. None until reserved (or w == 0).
        self._fp8_ctx_mla_kv_len_cap = None
        if self._kv_cache_manager_v2_flag("requires_unified_layer_specs"):
            if self._get_embedded_draft_layer_specs():
                raise ValueError("This KV manager needs a standalone drafter")
            if self._standalone_draft_placement() != "appended":
                reason = (self._dflash_unify_blocker()
                          or "shared draft KV is disabled")
                raise ValueError(
                    f"{self._kv_cache_manager_cls.__name__} requires unified "
                    f"target and draft KV layers: {reason}")

    def _can_reshard_mixed_draft_kv(
            self, layers: tuple[KVCacheLayerSpec, ...]) -> bool:
        """Check that target and draft views split the same global heads without replication."""
        mapping = self._mapping
        if mapping.pp_size != 1 or mapping.cp_size != 1:
            return False
        model = self._model_engine.model
        if model is None:
            return False
        target = model.model_config.pretrained_config
        draft = self._get_draft_kv_model_config().pretrained_config
        if target is None or draft is None:
            return False
        heads = target.num_key_value_heads
        tp = config_utils.kv_cache_tp_size(mapping)
        if (not isinstance(heads, int) or heads <= 0 or heads % tp
                or draft.num_key_value_heads != heads):
            return False
        # Local counts alone cannot distinguish a partition from replicated heads.
        local_heads = heads // tp
        return bool(layers) and all(
            layer.num_kv_heads == local_heads and layer.kv_factor == 2
            and layer.head_dim == layers[0].head_dim for layer in layers)

    def _reject_unused_v2_only_fields(self, mapping: Mapping,
                                      llm_args: TorchLlmArgs) -> None:
        """Raise for KV cache fields the resolved manager or executor loop would ignore."""
        kv_cache_config = self._kv_cache_config
        used_fields = {
            "remote_cache_config":
            kv_cache_config.remote_cache_config is not None,
            "defer_generation_only_release":
            kv_cache_config.defer_generation_only_release,
            "disagg_gen_prealloc_tokens":
            kv_cache_config.disagg_gen_prealloc_tokens > 0,
        }
        for field, is_set in used_fields.items():
            if is_set and not self._is_kv_cache_manager_v2:
                raise ValueError(
                    f"kv_cache_config.{field} requires KVCacheManagerV2, but "
                    f"{self._kv_cache_manager_cls.__name__} was selected. Set "
                    "kv_cache_config.use_kv_cache_manager_v2=True and disable "
                    "features that fall back to V1.")
        # TorchLlmArgs rejects the same at parse time; this sees the resolved values.
        if kv_cache_config.defer_generation_only_release and (
                llm_args.disable_overlap_scheduler or mapping.pp_size > 1):
            raise ValueError(
                "kv_cache_config.defer_generation_only_release is used only "
                "by the overlap scheduler loop, which needs "
                "disable_overlap_scheduler=False and pipeline parallel size 1.")
        if kv_cache_config.defer_generation_only_release and not self._is_disagg:
            logger.warning(
                "kv_cache_config.defer_generation_only_release has no effect "
                "without a cache transceiver: only the generation-only "
                "requests of a disaggregated generation server are released "
                "late.")
        if (kv_cache_config.disagg_gen_prealloc_tokens > 0
                and not self._is_disagg):
            logger.warning(
                "kv_cache_config.disagg_gen_prealloc_tokens has no effect "
                "without a cache transceiver: only disaggregated generation "
                "servers preallocate tokens on admission.")

    @property
    def _is_agg_helix(self) -> bool:
        """Whether this executor runs aggregated Helix (no cache transceiver)."""
        return self._mapping.has_cp_helix() and not self._is_disagg

    def _get_model_kv_cache_manager_cls(
        self,
        kv_cache_config_override: Optional[KvCacheConfig] = None,
    ):
        kv_cache_config = (kv_cache_config_override if kv_cache_config_override
                           is not None else self._kv_cache_config)
        model_config = self._model_engine.model.model_config
        cls = get_kv_cache_manager_cls(
            model_config,
            kv_cache_config,
            is_disagg=self._is_disagg,
            cache_transceiver_config=self._cache_transceiver_config,
            model_declares_manager=runtime_hooks_of(
                self._model_engine.model).kv_cache_manager_cls is not None)
        cls = self._validate_or_fallback_kv_cache_manager_v2(
            cls, model_config, kv_cache_config)
        is_hybrid = declares_recurrent_state(model_config)
        if is_hybrid:
            logger.info_once(
                f"Selected hybrid KV cache manager: {cls.__name__}",
                key=f"hybrid_kv_cache_manager_{cls.__name__}")
        # Compatibility managers do not support MTP block reuse. Warn at the
        # routing site so users see the concrete manager selected for the
        # incompatible combination.
        if is_hybrid \
                and kv_cache_config.enable_block_reuse \
                and self._speculative_config is not None:
            if not issubclass(cls, MambaHybridCacheManagerV2):
                logger.warning(
                    "Block reuse does not work with MTP for hybrid linear models "
                    f"when using non-V2 Mamba cache manager {cls.__name__}")
        return model_declared_kv_cache_manager_cls(self._model_engine.model,
                                                   cls)

    def _validate_or_fallback_kv_cache_manager_v2(
            self,
            kv_cache_manager_cls,
            model_config: ModelConfig,
            kv_cache_config: Optional[KvCacheConfig] = None):
        config = model_config.pretrained_config
        # Use ``issubclass`` rather than identity equality so V2 subclasses
        # (e.g. ``MiniMaxM3KVCacheManagerV2`` from the sparse-attention path)
        # also go through the V2-incompatible-feature gate below.
        if issubclass(kv_cache_manager_cls, KVCacheManagerV2):
            sparse_attn_config = model_config.sparse_attention_config
            # An algorithm that keeps the dense KV cache, such as Skip Softmax,
            # follows the dense V2 rules below.
            uses_sparse_kv_cache_manager = (
                sparse_attn_config is not None and
                not getattr(sparse_attn_config, "uses_dense_kv_cache", False))
            quant_config = getattr(model_config, "quant_config", None)
            fp4_mla = (sparse_attn_config is None and is_mla(config)
                       and quant_config is not None
                       and quant_config.quant_mode.has_fp4_kv_cache())
            is_hybrid = declares_recurrent_state(model_config)
            incompat = kv_cache_manager_v2_incompatible_features(
                self._max_beam_width)
            # Sparse attention with its own KV cache manager: ModelEngine only
            # forwards cache_indirection when the metadata type is exactly
            # TrtllmAttentionMetadata, and these algorithms' backends use a
            # subclass, so beams would read beam 0's unmapped prompt rows. Their
            # managers' own block tables (indexer K-cache, pool block indices)
            # are beam-0 only as well. Skip Softmax keeps the dense KV cache and
            # runs plain TrtllmAttention, so it is not affected.
            # Disaggregated serving transfers the shared prompt in beam 0.
            # The C++ V2 cache expands beams after receive completion, copying
            # the prompt's partial tail before the first generation step.
            if (self._max_beam_width is not None and self._max_beam_width > 1
                    and (is_hybrid or uses_sparse_kv_cache_manager or fp4_mla)
                    and "max_beam_width > 1" not in incompat):
                incompat.append("max_beam_width > 1")
            if incompat:
                incompat_str = ", ".join(incompat)
                # Never silently replace a sparse V2 manager with V1. Some
                # sparse models require V2 structurally; for models such as DSA
                # that support both managers, fallback would ignore the user's
                # explicit manager selection.
                if uses_sparse_kv_cache_manager:
                    raise NotImplementedError(
                        f"KVCacheManagerV2 for sparse-attention models "
                        f"(algorithm={sparse_attn_config.algorithm!r}) is not "
                        f"supported with "
                        f"{incompat_str}. Disable the incompatible features to "
                        f"run sparse-attention models.")
                if _has_variable_kv_cache_geometry(model_config):
                    raise NotImplementedError(
                        f"Variable per-layer KV geometry requires KVCacheManagerV2, "
                        f"which is not yet supported with {incompat_str}. "
                        f"Disable these features to run this model.")
                if fp4_mla:
                    raise NotImplementedError(
                        "FP4 MLA requires Fp4MlaKVCacheManagerV2, which is "
                        f"not yet supported with {incompat_str}. Disable these "
                        "features to run FP4 MLA.")
                if is_hybrid:
                    raise NotImplementedError(
                        "Hybrid Mamba KVCacheManagerV2 does not support "
                        f"{incompat_str}; automatic fallback is unavailable "
                        "for hybrid linear models. Disable the "
                        "incompatible features to run hybrid linear models.")
                if kv_cache_config is None:
                    kv_cache_config = self._kv_cache_config
                if kv_cache_config.block_reuse_config.policy != "all_reusable":
                    raise NotImplementedError(
                        "Non-default block_reuse_config.policy requires "
                        "KVCacheManagerV2, which is not supported with "
                        f"{incompat_str}.")
                if kv_cache_config.block_reuse_config.swa_endpoint_rewind_tokens > 0:
                    raise NotImplementedError(
                        "block_reuse_config.swa_endpoint_rewind_tokens requires "
                        "KVCacheManagerV2, which is not supported with "
                        f"{incompat_str}.")
                # Plain V2 (explicitly enabled or selected by a model preference):
                # V2 was a preference, not a structural requirement, so we can
                # safely fall back to V1.
                logger.warning(
                    "KVCacheManagerV2 is not supported with %s. "
                    "Falling back to KVCacheManager.", incompat_str)
                return KVCacheManager
        return kv_cache_manager_cls

    def _enable_kv_cache_stats(self) -> bool:
        return (self._llm_args.enable_iter_perf_stats
                or getattr(self._llm_args, "return_perf_metrics", False))

    def _per_manager_cache_cost(self,
                                manager_cls,
                                model_config,
                                kv_cache_config: Optional[KvCacheConfig] = None,
                                *,
                                is_draft: bool = False,
                                mapping=None,
                                tokens_per_block: Optional[int] = None,
                                include_request_cost: bool = False,
                                **extra_kwargs) -> CacheCost:
        kv_cache_config = (kv_cache_config if kv_cache_config is not None else
                           self._kv_cache_config)
        if tokens_per_block is None:
            tokens_per_block = self._tokens_per_block
        if is_draft:
            extra_kwargs = _with_draft_kv_opt_ins(manager_cls,
                                                  self._draft_kv_opt_ins,
                                                  extra_kwargs)
        extra_kwargs["max_seq_len"] = self._max_seq_len
        if not is_draft:
            draft_specs = self._get_embedded_draft_layer_specs()
            if draft_specs:
                extra_kwargs["layer_specs"] = draft_specs
            else:
                placement = self._standalone_draft_placement()
                if placement == "managed":
                    extra_kwargs = {
                        **self._unified_draft_cache_kwargs,
                        **extra_kwargs
                    }
                elif placement == "appended":
                    extra_kwargs[
                        "layer_specs"] = self._build_unified_dflash_layer_specs(
                            kv_cache_config)
                    extra_kwargs["shared_draft_block_width"] = (
                        self._unified_drafter_block_width())
                    # V2 clamps explicit windows again when costing tokens
                    # and requests. Use the final layout, not the profiling cap.
                    extra_kwargs["max_seq_len"] = self._unification_max_seq_len
        # Plain V2 reads all windows from explicit specs. A target-only check
        # would reject valid pool ratios that also cover draft windows.
        has_complete_layer_specs = (manager_cls is KVCacheManagerV2
                                    and bool(extra_kwargs.get("layer_specs")))
        if not is_draft and not has_complete_layer_specs:
            derived_windows = _derive_v2_layer_type_attention_windows(
                kv_cache_config, manager_cls, model_config, self._max_seq_len)
            if derived_windows is not None:
                # Cost the manager with the per-layer windows
                # `_create_kv_cache_manager` builds it with, so the budget
                # split between the target and draft managers matches their
                # pools. The draft manager never derives (see there).
                kv_cache_config = kv_cache_config.model_copy(
                    update={"max_attention_window": derived_windows})
        model = (self._model_engine.model
                 if not is_draft and self._model_engine is not None else None)
        cost = CacheCost.from_raw(
            manager_cls.get_cache_size_per_token(
                model_config,
                mapping if mapping is not None else self._mapping,
                tokens_per_block=tokens_per_block,
                max_batch_size=self._max_batch_size,
                gen_preemption_headroom=self._gen_preemption_headroom,
                max_num_tokens=self._max_num_tokens,
                kv_cache_config=kv_cache_config,
                spec_config=self._speculative_config,
                is_draft=is_draft,
                is_disagg=self._is_disagg,
                disable_overlap_scheduler=self._disable_overlap_scheduler,
                model=model,
                **extra_kwargs))
        if include_request_cost:
            if cost.bytes_per_request is None:
                bytes_per_request = self._per_manager_request_estimate(
                    manager_cls,
                    "get_cache_bytes_per_request",
                    model_config,
                    kv_cache_config,
                    mapping=mapping,
                    tokens_per_block=tokens_per_block,
                    is_draft=is_draft,
                    # Zero is a valid weight: a manager whose entire retention
                    # is intercept-funded spends nothing per request from the
                    # slope budget.
                    allow_zero=True,
                    **extra_kwargs)
                if bytes_per_request is not None:
                    cost = dataclasses.replace(
                        cost, bytes_per_request=bytes_per_request)
            if cost.quota_per_request is None:
                quota_per_request = self._per_manager_request_estimate(
                    manager_cls,
                    "get_cache_quota_per_request",
                    model_config,
                    kv_cache_config,
                    mapping=mapping,
                    tokens_per_block=tokens_per_block,
                    is_draft=is_draft,
                    **extra_kwargs)
                if quota_per_request is not None:
                    cost = dataclasses.replace(
                        cost, quota_per_request=quota_per_request)
        return cost

    def _per_manager_request_estimate(self,
                                      manager_cls,
                                      method_name: str,
                                      model_config,
                                      kv_cache_config: KvCacheConfig,
                                      *,
                                      mapping=None,
                                      tokens_per_block: Optional[int] = None,
                                      is_draft: bool = False,
                                      allow_zero: bool = False,
                                      **extra_kwargs) -> Optional[int]:
        """Per-request byte estimate from a manager classmethod, or None.

        None when the manager class does not model per-request spend (only
        ``KVCacheManagerV2`` and subclasses do) or declines (see the manager
        method's docstring for when).
        """
        estimate_method = getattr(manager_cls, method_name, None)
        if estimate_method is None:
            return None
        estimate = estimate_method(
            model_config,
            mapping if mapping is not None else self._mapping,
            tokens_per_block=(tokens_per_block if tokens_per_block is not None
                              else self._tokens_per_block),
            max_batch_size=self._max_batch_size,
            max_num_tokens=self._max_num_tokens,
            kv_cache_config=kv_cache_config,
            spec_config=self._speculative_config,
            is_draft=is_draft,
            **extra_kwargs)
        # Mocked manager classes in tests return non-int sentinels; treat
        # anything but a usable int as "no estimate".
        if isinstance(estimate, int) and (estimate > 0 or
                                          (allow_zero and estimate == 0)):
            return estimate
        return None

    def _get_one_model_draft_layer_mask(self) -> List[bool]:
        """Return the same draft-only mask used by runtime construction."""
        num_draft_layers = self._get_num_draft_layers()
        if self._speculative_config.spec_dec_mode.is_external_drafter():
            return [True] * num_draft_layers
        target_num_layers = (self._model_engine.model.model_config.
                             pretrained_config.num_hidden_layers)
        return [False] * target_num_layers + [True] * num_draft_layers

    def _get_kv_size_per_token(
        self,
        kv_cache_config: Optional[KvCacheConfig] = None,
        *,
        include_cross: bool = True,
    ) -> CacheCost:
        """Aggregate target, draft, and optional cross KV costs as a CacheCost.

        ``max_batch_size`` and ``kv_cache_config`` are passed unconditionally;
        managers that don't need them ignore via ``**kwargs``.
        """
        kv_cache_config = (kv_cache_config if kv_cache_config is not None else
                           self._kv_cache_config)
        model_config = self._model_engine.model.model_config
        use_separate_draft_kv_cache = (
            self._should_create_separate_draft_kv_cache())
        total = self._per_manager_cache_cost(
            self._kv_cache_manager_cls,
            model_config,
            kv_cache_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache)
        if include_cross and self._is_encoder_decoder():
            total += CacheCost.from_raw(self._get_cross_kv_size_per_token())
        draft_cost = self._get_draft_cache_cost(
            kv_cache_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
        if draft_cost is not None:
            total += draft_cost
        return total

    def _get_draft_cache_cost(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        use_separate_draft_kv_cache: bool,
        include_request_cost: bool = False,
    ) -> Optional[CacheCost]:
        """Return the draft manager's standalone cache cost, if it has one.

        Under helix CP the drafter is dense rather than helix-sharded, so it is
        costed with the same repurposed mapping runtime construction uses, then
        the slope is multiplied by cp_size to express it per rank-LOCAL target
        token (the target stores only every cp_size-th page per rank).
        Intercepts are per-request rank-local bytes and stay unscaled.
        """
        draft_mapping = self._get_draft_mapping()
        helix_cp_scale = 1
        if self._mapping.has_cp_helix():
            helix_cp_scale = self._mapping.cp_size

        def scaled(cost: CacheCost) -> CacheCost:
            # Rescale only the slope: every other cost component (e.g. the
            # fixed intercept) is per-request rank-local bytes and stays
            # unscaled. dataclasses.replace keeps any component the rescale
            # does not touch, where rebuilding the CacheCost from named
            # fields would silently drop it.
            return dataclasses.replace(cost, slope=cost.slope * helix_cp_scale)

        if use_separate_draft_kv_cache:
            # One-model draft with separate KV cache layout.
            # Pass num_layers explicitly since the HF config may report a
            # different layer count than what is actually used at runtime
            # (e.g. EAGLE3: config says 1, runtime uses 4).
            # For PP, draft layers are only on the last rank (see
            # get_pp_layers), so only that rank should include draft cost.
            # _get_draft_kv_model_config(), not _get_effective_draft_config():
            # the cost charged here must be the cost of the pool that
            # _create_one_model_draft_kv_cache_manager actually allocates.
            effective_draft_config = self._get_draft_kv_model_config()
            draft_kv_cache_config = self._get_one_model_draft_kv_cache_config(
                kv_cache_config, self._max_seq_len)
            # Charge the page size the pool is allocated with, not the
            # target's: per-request quotas round up to whole pages.
            draft_tokens_per_block = self._get_draft_tokens_per_block()
            # Resolve draft manager class from draft config — may differ
            # from target (e.g. hybrid target + plain transformer draft).
            # The target model's RuntimeHooks.kv_cache_manager_cls does not
            # apply to it.
            draft_kv_cache_manager_cls = get_kv_cache_manager_cls(
                effective_draft_config,
                draft_kv_cache_config,
                is_disagg=self._is_disagg,
                cache_transceiver_config=self._cache_transceiver_config)
            draft_kv_cache_manager_cls = self._validate_or_fallback_kv_cache_manager_v2(
                draft_kv_cache_manager_cls, effective_draft_config,
                draft_kv_cache_config)
            if self._speculative_config.spec_dec_mode.is_external_drafter():
                # External drafter: layers start from 0, normal PP distribution
                if self._is_standalone_draft_pool():
                    per_token_cost = self._standalone_draft_per_token_cost(
                        draft_kv_cache_manager_cls, effective_draft_config,
                        draft_kv_cache_config, draft_mapping,
                        draft_tokens_per_block)
                    return scaled(
                        self._standalone_draft_pool_cost(
                            per_token_cost, kv_cache_config,
                            draft_tokens_per_block))
                return scaled(
                    self._per_manager_cache_cost(
                        draft_kv_cache_manager_cls,
                        effective_draft_config,
                        draft_kv_cache_config,
                        mapping=draft_mapping,
                        tokens_per_block=draft_tokens_per_block,
                        is_draft=True,
                        include_request_cost=include_request_cost))
            elif self._mapping.is_last_pp_rank():
                # EAGLE3/MTP: draft layers only on last PP rank
                return scaled(
                    self._per_manager_cache_cost(
                        draft_kv_cache_manager_cls,
                        effective_draft_config,
                        draft_kv_cache_config,
                        mapping=draft_mapping,
                        tokens_per_block=draft_tokens_per_block,
                        num_layers=self._get_num_draft_layers(),
                        is_draft=True,
                        include_request_cost=include_request_cost))
        return None

    def _cal_max_memory(self, peak_memory, total_gpu_memory, fraction,
                        allocated_bytes: int) -> tuple[int, int]:
        """
        Return available bytes before the fraction and the resulting KV budget.

        NOTE: `allocated_bytes` is the total KV-cache memory that must be pre-allocated during the estimation phase (for both the main and draft models) so the estimation run can complete successfully. When computing `available_kv_mem`, add this amount back in.
        """
        kv_size_per_token = self._get_kv_size_per_token()

        before_fraction = total_gpu_memory - peak_memory + allocated_bytes
        available_kv_mem = before_fraction * fraction
        logger.info(
            f"Peak memory during memory usage profiling (torch + non-torch): {peak_memory / (GB):.2f} GiB, "
            f"available KV cache memory when calculating max tokens: {available_kv_mem / (GB):.2f} GiB, "
            f"fraction is set {fraction}, kv size per token is {kv_size_per_token}. device total memory {total_gpu_memory / (GB):.2f} GiB, "
            f"temporary kv cache memory during profiling {allocated_bytes / (GB):.2f} GiB"
        )
        return before_fraction, int(available_kv_mem)

    def _get_mla_chunked_profile_length(self, input_seq_len: int) -> int | None:
        """Length needed to profile two full cached-KV chunks with a full query."""
        model_config = self._model_engine.model.model_config
        if (not is_mla(model_config.pretrained_config)
                or model_config.attn_backend != "TRTLLM"):
            return None
        # An algorithm that keeps the dense KV cache, such as Skip Softmax,
        # preserves dense MLA. DSA-style hooks can switch to absorption before
        # this request reaches a full cached-KV chunk.
        sparse_attn_config = model_config.sparse_attention_config
        if sparse_attn_config is not None and not getattr(
                sparse_attn_config, "uses_dense_kv_cache", False):
            return None
        # Beam search and speculative decoding use this same dense context
        # path. Their extra KV capacity is accounted for by
        # _get_token_num_for_estimation; neither needs a separate exclusion.
        features = self._model_engine.attn_runtime_features
        if not features.chunked_prefill or features.chunk_size <= 0:
            return None
        # MLA.forward_context uses full-gather on Hopper even when scheduler
        # chunking is enabled. Only the SM100+ path bounds cached-KV staging.
        if get_sm_version() < 100:
            return None

        kv_chunk_tokens = (features.chunk_size *
                           features.chunked_prefill_buffer_batch_size)
        # The previous loop's K/V tensors can remain live while the next
        # chunk is expanded. Exercise two full cached-KV chunks in one forward
        # to include this overlap, alongside a full query budget. Round the
        # prefix up to a scheduler-step boundary so the final query is full.
        cached_tokens = (ceil_div(2 * kv_chunk_tokens, self._max_num_tokens) *
                         self._max_num_tokens)
        profile_length = cached_tokens + self._max_num_tokens
        if profile_length > input_seq_len:
            # A short-context workload may fill the KV chunk through fan-out;
            # a single long request cannot cover that case. Keep its reserve.
            return None
        return profile_length

    def _create_dummy_context_requests(
            self, input_seq_len: int) -> List[trtllm.Request]:
        # Keep the LLM dummy text-only so it can always fill max_num_tokens.
        # The MM encoder is profiled independently at its own token budget.
        requests = []
        vocab_size = self._model_engine.model.model_config.pretrained_config.vocab_size
        max_num_tokens = self._max_num_tokens
        max_beam_width = self._max_beam_width

        self._mla_chunked_profile_length = self._get_mla_chunked_profile_length(
            input_seq_len)
        if self._mla_chunked_profile_length is not None:
            input_seq_len = self._mla_chunked_profile_length
            remaining_tokens = input_seq_len
            logger.info(
                "Profiling chunked MLA with a cached prefix: "
                f"prompt length {input_seq_len}, query budget {max_num_tokens}."
            )
        else:
            input_seq_len = min(max_num_tokens, input_seq_len)
            remaining_tokens = max_num_tokens
            self._profiled_prompt_len = input_seq_len
        while remaining_tokens > 0:
            input_seq_len = min(input_seq_len, remaining_tokens)
            input_tokens = torch.randint(low=0,
                                         high=vocab_size,
                                         size=(input_seq_len, )).tolist()
            request = trtllm.Request(input_tokens,
                                     max_tokens=1,
                                     streaming=False,
                                     sampling_config=trtllm.SamplingConfig(
                                         beam_width=max_beam_width, ),
                                     output_config=trtllm.OutputConfig(),
                                     end_id=-1)
            if use_mrope(self._model_engine.model):
                multimodal_data = {
                    "mrope_config": {
                        "mrope_position_ids":
                        torch.zeros(3, 1, input_seq_len, dtype=torch.int32),
                        "mrope_position_deltas":
                        torch.zeros(1, 1, dtype=torch.int32)
                    }
                }
                setattr(request, "py_multimodal_data", multimodal_data)
            setattr(request, "py_conversation_params", None)
            requests.append(request)
            remaining_tokens -= input_seq_len
        if self._mapping.enable_attention_dp:
            requests = requests * self._mapping.tp_size
        return requests

    def _create_dummy_encoder_inputs(
            self) -> tuple[list[MultimodalParams], int, int] | None:
        """Build one processed MM encoder batch and return its token and item limits."""
        model = self._model_engine.model
        mm_config = getattr(self._llm_args, "multimodal_config", None)
        explicit = mm_config is not None and mm_config.encoder_data_parallel_size is not None
        if explicit:
            model = getattr(model, "_orig_mod", model)
        if not isinstance(model, MultimodalModelMixin):
            return None
        if isinstance(
                self._profiling_stage_data,
                dict) and not self._profiling_stage_data.get("enable_mm_reqs"):
            return None
        if explicit:
            if _active_encoder_layout(model) is None:
                return None
        elif mm_encoder_disabled(model) or (hasattr(model, "mm_encoder")
                                            and model.mm_encoder is None):
            return None

        input_processor = self._model_engine.input_processor
        encoder_max_num_tokens = self._model_engine.encoder_max_num_tokens
        if encoder_max_num_tokens is None or encoder_max_num_tokens <= 0:
            return None
        if getattr(self._llm_args, "encoder_max_num_tokens", None) is None:
            # A Modeling V2 tower can run one call larger than the default
            # budget. Profile that call unless the user set the budget.
            encoder_max_num_tokens = max(encoder_max_num_tokens,
                                         _mm_max_call_tokens(model))

        try:
            max_tokens_per_item = _mm_max_tokens_per_item(
                model,
                input_processor,
                max_num_encoder_tokens=encoder_max_num_tokens)
            token_cap, item_cap, counts = _mm_encoder_profile_capacity(
                max_tokens_per_item, encoder_max_num_tokens,
                self._model_engine.encoder_batch_size)
            if not counts:
                return None
            mm_data = _mm_dummy_data(
                model,
                input_processor,
                next(iter(counts)),
                max_num_encoder_tokens=encoder_max_num_tokens,
                mm_counts=counts,
                dtype=model.dtype,
            )
        except NotImplementedError:
            logger.info("Multimodal memory profiling skipped: "
                        f"{type(input_processor).__name__} does not implement "
                        "get_dummy_mm_data().")
            return None
        if not mm_data:
            return None
        if not isinstance(mm_data, dict):
            raise ValueError(
                "get_dummy_mm_data() must return a multimodal_data "
                "dictionary")
        return [MultimodalParams(multimodal_data=mm_data)], token_cap, item_cap

    def _encode_dummy_inputs(
        self,
        encoder_profile_scope: Callable[
            [], AbstractContextManager[None]] = nullcontext,
    ) -> Optional[torch.Tensor]:
        """Run the full-budget MM encoder and retain equivalent store output."""
        profile = self._create_dummy_encoder_inputs()
        if profile is None:
            return None
        encoder_inputs, token_cap, item_cap = profile

        model = self._model_engine.model
        model = getattr(model, "_orig_mod", model)
        with encoder_profile_scope(), torch.inference_mode():
            for encoder_input in encoder_inputs:
                encoder_input.to_device(
                    "multimodal_data",
                    "cuda",
                    pin_memory=prefer_pinned(),
                    target_keywords=getattr(model,
                                            "multimodal_data_device_paths",
                                            None),
                )
            # The clone is retained only for memory accounting; no tensor
            # data is consumed after this profiling forward returns.
            with discard_nccl_window_tensor_outputs(encoder_inputs):
                # A shared encoder TP pass holds the gathered inputs of a
                # group, up to one step, beside this rank's own inputs.
                # Hold a second copy during the forward to count it.
                gathered_inputs = [
                    leaf.clone() for leaf in tree_flatten(
                        [p.multimodal_data for p in encoder_inputs])[0]
                    if isinstance(leaf, torch.Tensor) and leaf.is_cuda
                ] if getattr(self._model_engine,
                             "mm_encoder_collective_required", False) else ()
                _set_mm_encoder_capacity(model, token_cap, item_cap)
                output = _run_encoder_on_replica(model, encoder_inputs)
                del gathered_inputs
                # The runtime store owns detached copies rather than views
                # of an encoder batch. Reproduce that allocation boundary.
                return output.detach().clone()

    def _get_multimodal_encoder_memory_reserve(self,
                                               profiled_output_bytes: int = 0
                                               ) -> int:
        """Reserve the unprofiled encoder store and chunk-assembly copies."""
        encoder_cache = self._model_engine.mm_encoder_cache
        if encoder_cache is None:
            return 0
        reserve = encoder_cache.max_bytes
        if self._model_engine.mm_encoder_item_scheduling_enabled:
            # Item outputs live only in the store, so the retained profiling
            # output already occupies part of it. Inline encoding keeps its
            # batch output beside the store's copies; the retained output
            # stands in for that batch, so the whole store stays unprofiled.
            reserve = max(0, reserve - profiled_output_bytes)
            # The text-only dummy does not assemble cached MM rows for LLM
            # prefill. Per-request joins and their batch-wide join can coexist.
            # Both contain only current-chunk rows, bounded by the LLM token
            # budget even when many requests reuse the same cached item.
            chunk_output_bytes = (
                self._max_num_tokens *
                self._model_engine.bytes_per_mm_encoder_embedding)
            reserve += 2 * chunk_output_bytes
        return reserve

    def _get_penalty_workspace_reserve(self, py_executor) -> int:
        """Bytes the overlap headroom adds to the sampler's penalty workspace.

        See ``get_overlap_headroom_penalty_workspace_bytes``. Sized from the
        profiling executor's own ``PenaltyStore`` so it follows the sampler that
        will serve.
        """
        store = get_penalty_store(getattr(py_executor, "sampler", None))
        if store is None:
            return 0
        return get_overlap_headroom_penalty_workspace_bytes(
            max_num_sequences=store.max_num_sequences,
            num_sequences_without_headroom=compute_max_num_sequences(
                self._mapping,
                self._max_batch_size,
                self._llm_args.disable_overlap_scheduler,
                enable_overlap_headroom=False,
                gen_preemption_headroom=self._gen_preemption_headroom),
            max_beam_width=store.max_beam_width,
            vocab_size=resolve_vocab_size(
                self._model_engine.model.model_config.pretrained_config))

    def _get_token_num_for_estimation(self) -> int:
        """Compute KV cache capacity required for estimate_max_kv_cache_tokens to succeed."""
        agg_helix = self._is_agg_helix
        if _cp_splits_kv(self._mapping) and not agg_helix:
            raise ValueError(
                "KV cache size estimation supports Ulysses and aggregated Helix "
                "context parallelism.")
        # Under aggregated helix the estimation cache is sized in global
        # tokens, and requests cannot share a ledger block (one page per CP
        # rank).
        tokens_per_block = self._tokens_per_block
        if agg_helix:
            tokens_per_block *= self._mapping.cp_size
        # estimate_max_kv_cache_tokens submits self._dummy_reqs
        num_cache_blocks = 0
        num_extra_tokens_per_seq = 1  # account for generated tokens
        spec_cfg = self._speculative_config
        if not self._llm_args.disable_overlap_scheduler and spec_cfg is not None:
            num_extra_tokens_per_seq += spec_cfg.tokens_per_gen_step - 1

        if spec_cfg is not None:
            num_extra_tokens_per_seq += spec_cfg.tokens_per_gen_step - 1
            num_extra_tokens_per_seq += get_num_extra_kv_tokens(spec_cfg)
            num_extra_tokens_per_seq += self._unified_draft_cache_kwargs.get(
                "draft_scratch_tokens", 0)

        if self._dummy_reqs is None:
            self._dummy_reqs = self._create_dummy_context_requests(
                max(1, self._net_max_seq_len - 1))
        for req in self._dummy_reqs:
            num_req_tokens = len(req.input_token_ids) + num_extra_tokens_per_seq
            # Requests cannot share KV cache blocks. Round up to nearest integer multiple of block size.
            num_cache_blocks += ceil_div(num_req_tokens, tokens_per_block)

        # With ADP enabled, _create_dummy_context_requests produces tp_size
        # copies so each rank gets work during the estimation warmup. But the
        # scheduler distributes them evenly (1 per rank), so each rank's KV
        # cache only needs capacity for its own share, not all of them.
        if self._mapping.enable_attention_dp and self._mapping.tp_size > 1:
            num_cache_blocks = (num_cache_blocks + self._mapping.tp_size -
                                1) // self._mapping.tp_size

        # Max cuda graph warmup required tokens
        max_cuda_graph_bs = min(self._model_engine.batch_size,
                                self._model_engine.max_cuda_graph_batch_size)
        # Round up the max seq len to the block size
        max_seq_len_blocks = ceil_div(self._model_engine.max_seq_len + 1,
                                      tokens_per_block)
        cuda_graph_warmup_block = max_seq_len_blocks + max_cuda_graph_bs - 1
        num_cache_blocks = max(cuda_graph_warmup_block, num_cache_blocks)

        # This is the minimal blocks required to run with max bs
        # If not able to allocate self._model_engine.batch_size blocks, the max batch size should be adjusted.
        num_cache_blocks = max(num_cache_blocks, self._model_engine.batch_size)

        # KVCacheManagerV2 divides the quota derived from max_tokens across its
        # pool groups. Scale the dummy workload by the inferred group count so
        # each pool can hold a max-length request. This covers both VSWA pools
        # (distinct attention windows) and hybrid recurrent/attention pools
        # (distinct layer types without sliding windows).
        num_pool_groups = 1
        if self._is_kv_cache_manager_v2:
            unified_layer_specs = self._build_unified_dflash_layer_specs(
                self._kv_cache_config)
            if (unified_layer_specs
                    and not self._kv_cache_manager_describes_target_layers()):
                # Target and draft layers can differ in page size and life
                # cycle, so the group count comes from the combined layout. In a
                # manager hosting draft layers the dummy workload is the
                # target's: the quota from max_tokens already charges the draft
                # lifecycle its own pages, as a separate draft pool's quota would.
                hosts_draft_layers = self._kv_cache_manager_hosts_draft_layers()
                num_pool_groups = _get_num_storage_pool_groups([
                    spec
                    for spec in unified_layer_specs if not hosts_draft_layers
                    or spec.owner is KVCacheLayerOwner.TARGET
                ], self._tokens_per_block)
            else:
                model_cfg = self._model_engine.model.model_config
                num_pool_groups = _get_num_pool_groups_for_estimation(
                    model_cfg,
                    self._model_engine.max_seq_len,
                    self._kv_cache_config,
                )
                if unified_layer_specs:
                    # Appended draft layers for a manager that describes its own target layers.
                    num_pool_groups += _get_num_storage_pool_groups(
                        unified_layer_specs, self._tokens_per_block)
                if self._unified_draft_cache_kwargs:
                    # The unified draft layers form a pool group of their own.
                    num_pool_groups += 1
            embedded_draft_specs = self._get_embedded_draft_layer_specs()
            if (embedded_draft_specs and not self._kv_cache_manager_cls.
                    draft_layers_share_pool_group(
                        self._model_engine.model.model_config,
                        self._mapping,
                        tokens_per_block=self._tokens_per_block,
                        spec_config=spec_cfg,
                        kv_cache_config=self._kv_cache_config,
                        layer_specs=embedded_draft_specs)):
                num_pool_groups += 1
        num_cache_blocks *= num_pool_groups

        # Dummy context requests use the configured maximum beam width. Scale
        # their block budget by the same value so the temporary KV cache used
        # during warm-up can accommodate those requests.
        num_cache_blocks *= self._max_beam_width

        max_num_tokens_for_estimation = (num_cache_blocks * tokens_per_block)
        # V2 capacity is controlled by max_gpu_total_bytes; max_tokens only
        # describes the dummy workload needed for estimation.
        if self._is_kv_cache_manager_v2:
            return max_num_tokens_for_estimation

        free_mem, _ = torch.cuda.mem_get_info()
        max_memory = self._kv_cache_config.free_gpu_memory_fraction * free_mem
        kv_size_per_token = self._get_kv_size_per_token()
        max_num_tokens_in_memory = (
            kv_size_per_token.tokens_for_budget(max_memory) //
            self._tokens_per_block * self._tokens_per_block)
        return min(max_num_tokens_for_estimation, max_num_tokens_in_memory)

    def release_encoder_profile_output(self) -> None:
        """Drop the retained encoder output when profiling or startup ends."""
        self._encoder_profile_output = None

    def try_prepare_estimation(
        self,
        encoder_profile_scope: Callable[
            [], AbstractContextManager[None]] = nullcontext,
    ) -> bool:
        """Prepare the temporary KV cache budget and profile an eligible encoder.

        The encoder runs before temporary executor allocation, resets CUDA peak
        statistics, and retains its output until capacity configuration or startup
        cleanup. The scope factory is entered only when the encoder probe runs.
        Return whether temporary-executor capacity estimation is required.
        """
        self.release_encoder_profile_output()
        self._encoder_transient_bytes = 0
        if self._skip_est:
            return False

        estimating_kv_cache = True
        agg_helix = self._is_agg_helix
        if _cp_splits_kv(self._mapping) and not agg_helix:
            estimating_kv_cache = False
            logger.info(
                "Disabling KV cache size estimation. Only Ulysses and aggregated "
                "Helix support estimation with context parallelism.")
            if self._is_kv_cache_manager_v2 and self._mapping.has_cp_helix():
                # Promote like the encoder-decoder case so build_managers
                # runs configure_kv_cache_capacity(), which sets the quota
                # KVCacheManagerV2 requires at construction (V1 stays local).
                # HELIX only: configure_kv_cache_capacity has no sizing path
                # for other CP types and would hit its assertion.
                self._skip_est = True
        model_config = self._model_engine.model.model_config
        if model_config.attn_backend == "VANILLA":
            # Make build_managers call configure_kv_cache_capacity() for
            # the V2 memory quota. Ulysses uses the standard TP sizing path.
            if (self._is_kv_cache_manager_v2
                    and not _cp_splits_kv(self._mapping)):
                self._skip_est = True
            estimating_kv_cache = False
            logger.info(
                "KV cache size estimation is not supported for Vanilla attention backend, disable it."
            )
        if getattr(model_config, "is_encoder_decoder", False):
            # The estimation dummies are text-only, and the cross-KV block
            # accounting needs an encoder length (getEncoderOutputLen throws).
            # _skip_est (not just the local flag) so build_managers runs
            # configure_kv_cache_capacity(), which KVCacheManagerV2 needs for
            # its memory quota — the TRTLLM_SKIP_KV_CACHE_ESTIMATION=1 path.
            self._skip_est = True
            estimating_kv_cache = False
            logger.info(
                "KV cache size estimation is not supported for encoder-decoder "
                "models, disable it.")

        if estimating_kv_cache:
            # User-provided pool sizing can underprovision the temporary
            # estimation cache and cause warmup to hang or fail. Override it
            # before budgeting, then restore it in configure_kv_cache_capacity().
            self._kv_cache_config.pool_ratio = None
            estimate_max_tokens = self._get_token_num_for_estimation()

            @contextmanager
            def profile_encoder_scope() -> Iterator[None]:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with encoder_profile_scope():
                    yield

            # Keep the output live for the later text-only run; the temporary
            # KV cache must not coexist with the full-budget encoder forward.
            if not self._profile_sparse_decode:
                self._encoder_profile_output = self._encode_dummy_inputs(
                    encoder_profile_scope=profile_encoder_scope)
            if self._encoder_profile_output is not None:
                torch.cuda.empty_cache()
                encoder_stats = torch.cuda.memory_stats()
                self._encoder_transient_bytes = (
                    encoder_stats["allocated_bytes.all.peak"] -
                    encoder_stats["allocated_bytes.all.current"])
                logger.info(
                    "Multimodal encoder transient memory during profiling: "
                    f"{self._encoder_transient_bytes / GB:.2f} GiB")
            max_tokens = min(
                estimate_max_tokens, self._kv_cache_config.max_tokens
            ) if self._kv_cache_config.max_tokens is not None else estimate_max_tokens
            self._kv_cache_config.avg_seq_len = self._max_seq_len
            if self._is_kv_cache_manager_v2:
                free_mem, _ = torch.cuda.mem_get_info()
                max_gpu_total_bytes = int(
                    self._kv_cache_config.free_gpu_memory_fraction * free_mem)
                if (self._max_gpu_total_bytes_in is not None
                        and self._max_gpu_total_bytes_in > 0):
                    max_gpu_total_bytes = min(max_gpu_total_bytes,
                                              self._max_gpu_total_bytes_in)
                self._kv_cache_config.max_gpu_total_bytes = max_gpu_total_bytes
                self._kv_cache_config.max_tokens = max_tokens
            else:
                self._kv_cache_config.max_tokens = max_tokens
        return estimating_kv_cache

    def _estimate_sparse_offload_reserved_device_bytes(self) -> int:
        """Estimate the device bytes sparse KV cache offload reserves before pool sizing.

        Mirrors ``KVCacheManagerV2``'s mandatory sparse-arena and batch-buffer
        deductions (``_get_sparse_arena_bytes`` + ``_get_sparse_batch_buffer_bytes``)
        so optional sizing deductions such as the NIXL bounce reserve never push
        a viable offload worker below the constructor's mandatory floor.
        """
        sparse_cfg = getattr(self, "_sparse_attention_config", None)
        get_offload = getattr(sparse_cfg, "get_kv_cache_offload_config", None)
        offload_cfg = get_offload() if callable(get_offload) else None
        if offload_cfg is None or getattr(self, "_model_engine", None) is None:
            return 0
        try:
            model_config = self._model_engine.model.model_config
            pretrained_config = model_config.pretrained_config
            text_config = getattr(pretrained_config, "text_config",
                                  None) or pretrained_config
            num_hidden_layers = int(text_config.num_hidden_layers)
            local_layers = (list(self._mapping.pp_layers(num_hidden_layers))
                            if self._mapping.pp_size > 1 else list(
                                range(num_hidden_layers)))
            if not local_layers:
                return 0
            tokens_per_block = int(self._tokens_per_block)
            max_batch_size = int(self._max_batch_size)
            max_seq_len = int(self._max_seq_len)
            quant_config = getattr(model_config, "quant_config", None)
            has_fp8 = bool(quant_config is not None
                           and quant_config.quant_mode.has_fp8_kv_cache())
            has_fp4 = bool(quant_config is not None
                           and quant_config.quant_mode.has_fp4_kv_cache())
            from tensorrt_llm.runtime.kv_cache_manager_v2 import (
                AttentionLayerConfig, BufferConfig, DataRole,
                GpuCacheTierConfig, KVCacheManagerConfig, LayerId,
                sparse_max_in_flight_units, sparse_resolve_max_cache_entries)

            from .kv_cache.kv_cache_manager_v2 import \
                _get_generation_kv_capacity
            from .kv_cache.sparse_offload_memory import (sparse_arena_bytes,
                                                         sparse_batch_shape,
                                                         sparse_cache_config)

            algorithm = getattr(sparse_cfg, "algorithm", None)
            layers: list[AttentionLayerConfig] = []
            scratch_bytes = 0
            spec_config = getattr(self, "_speculative_config", None)
            _, gen_headroom = _get_generation_kv_capacity(
                spec_config,
                is_draft=False,
            )
            max_blocks_per_seq = (
                (ceil_div(max_seq_len + gen_headroom, tokens_per_block) + 3) //
                4 * 4)
            disable_overlap = bool(
                getattr(self._llm_args, "disable_overlap_scheduler", False))
            sparse_max_in_flight_tokens = 1
            if spec_config is not None:
                sparse_max_in_flight_tokens = gen_headroom
                if not disable_overlap:
                    sparse_max_in_flight_tokens += int(
                        spec_config.tokens_per_gen_step)
            sparse_queries_per_request = (1 if spec_config is None else int(
                spec_config.tokens_per_gen_step))
            state_copies = (2
                            if getattr(self, "_enable_cuda_graph", True) else 1)

            if algorithm == "minimax_m3":
                from ..attention.backends.sparse.minimax_m3.cache_manager import \
                    default_sparse_layer_ids
                from ..attention.backends.sparse.offload import \
                    SparseOffloadState

                sparse_ids = set(
                    default_sparse_layer_ids(pretrained_config,
                                             num_hidden_layers))
                tp = (1 if self._mapping.enable_attention_dp else
                      self._mapping.tp_size)
                local_heads = max(1, int(text_config.num_key_value_heads) // tp)
                head_dim = int(
                    getattr(
                        text_config, "head_dim", text_config.hidden_size //
                        text_config.num_attention_heads))
                topk_blocks = int(getattr(sparse_cfg, "sparse_topk_blocks", 16))
                offload_topk = topk_blocks * local_heads
                sc = sparse_cache_config(
                    num_selected_units=offload_topk,
                    unit_tokens=tokens_per_block,
                    tokens_per_block=tokens_per_block,
                    max_seq_len=max_seq_len,
                    gpu_cache_factor=offload_cfg.gpu_cache_factor,
                    max_in_flight_tokens=sparse_max_in_flight_tokens,
                    include_partial_units=True,
                )
                index_dim = int(
                    getattr(sparse_cfg, "sparse_index_dim", None) or 128)
                index_elem = (1 if str(
                    getattr(sparse_cfg, "indexer_kv_dtype", "bf16")) == "fp8"
                              else 2)
                index_page = index_dim * index_elem * tokens_per_block
                elem = 1 if has_fp8 else 2
                for local_idx, global_layer in enumerate(local_layers):
                    if global_layer in sparse_ids:
                        if has_fp4:
                            data_page = (local_heads * (head_dim // 2) *
                                         tokens_per_block)
                            scale_page = (local_heads * (head_dim // 16) *
                                          tokens_per_block)
                            bufs = [
                                BufferConfig(role=DataRole("key"),
                                             size=data_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("value"),
                                             size=data_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("key_block_scale"),
                                             size=scale_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("value_block_scale"),
                                             size=scale_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("index_key"),
                                             size=index_page,
                                             is_sparse=False),
                            ]
                        else:
                            kv_page = (local_heads * head_dim * elem *
                                       tokens_per_block)
                            bufs = [
                                BufferConfig(role=DataRole("key"),
                                             size=kv_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("value"),
                                             size=kv_page,
                                             is_sparse=True,
                                             sparse_unit_chunks=local_heads),
                                BufferConfig(role=DataRole("index_key"),
                                             size=index_page,
                                             is_sparse=False),
                            ]
                        layers.append(
                            AttentionLayerConfig(
                                layer_id=LayerId(local_idx),
                                buffers=bufs,
                                sliding_window_size=None,
                                num_sink_tokens=None,
                                sparse_cache=sc,
                            ))
                    else:
                        dense_elem = 1 if (has_fp8 or has_fp4) else 2
                        kv_page = (local_heads * head_dim * dense_elem *
                                   tokens_per_block)
                        layers.append(
                            AttentionLayerConfig(
                                layer_id=LayerId(local_idx),
                                buffers=[
                                    BufferConfig(role=DataRole("key"),
                                                 size=kv_page),
                                    BufferConfig(role=DataRole("value"),
                                                 size=kv_page),
                                ],
                                sliding_window_size=None,
                                num_sink_tokens=None,
                            ))
                sparse_buf_counts = {4 if has_fp4 else 2}
                max_in_flight_units = sparse_max_in_flight_units(
                    sparse_max_in_flight_tokens, tokens_per_block)
                scratch_bytes = (state_copies * SparseOffloadState.device_bytes(
                    max_batch_size=max_batch_size,
                    topk=offload_topk,
                    max_in_flight_units=max_in_flight_units,
                    buffer_counts=sparse_buf_counts,
                    nvfp4_head_dim=None,
                    queries_per_request=sparse_queries_per_request,
                    unit_masks=True,
                ) + state_copies * max_batch_size *
                                 (offload_topk + 3 + max_blocks_per_seq) *
                                 torch.int32.itemsize)
            elif algorithm == "dsa":
                from ..attention.backends.sparse.dsa.cache_manager import (
                    DSA_SPARSE_UNIT_TOKENS, NVFP4_MLA_RESIDUAL_LAYOUT,
                    derive_indexer_k_cache_layer_mask,
                    get_nvfp4_mla_kv_cache_storage_extra_dim)
                from ..attention.backends.sparse.offload import \
                    SparseOffloadState

                rope_head_dim = int(getattr(text_config, "qk_rope_head_dim", 0))
                head_dim = int(text_config.kv_lora_rank) + rope_head_dim
                storage_head_dim = head_dim + (
                    get_nvfp4_mla_kv_cache_storage_extra_dim(
                        rope_head_dim, NVFP4_MLA_RESIDUAL_LAYOUT)
                    if has_fp4 else 0)
                index_topk = int(
                    getattr(sparse_cfg, "index_topk", 2048) or 2048)
                index_head_dim = int(
                    getattr(sparse_cfg, "index_head_dim", 128) or 128)
                total_dsa_layers = num_hidden_layers
                dsa_local_layers = list(local_layers)
                if spec_config is not None and not should_use_separate_draft_kv_cache(
                        spec_config):
                    num_spec_layers = int(get_num_spec_layers(spec_config) or 0)
                    if num_spec_layers > 0:
                        total_dsa_layers += num_spec_layers
                        if self._mapping.is_last_pp_rank():
                            dsa_local_layers.extend(
                                range(num_hidden_layers, total_dsa_layers))
                index_mask = derive_indexer_k_cache_layer_mask(
                    sparse_cfg, pretrained_config, total_dsa_layers)
                leader = dsa_local_layers[0]
                leader_of: dict[int, int] = {}
                for local_idx, layer in enumerate(dsa_local_layers):
                    if index_mask[layer] or local_idx == 0:
                        leader = layer
                    leader_of[layer] = leader
                counts: dict[int, int] = {}
                for leader_layer in leader_of.values():
                    counts[leader_layer] = counts.get(leader_layer, 0) + 1
                elem = 1 if has_fp8 else 2
                index_page = ((index_head_dim + 4) * tokens_per_block)
                for local_idx, layer in enumerate(dsa_local_layers):
                    ld = leader_of[layer]
                    sel_id = -(ld + 1) if counts[ld] > 1 else None
                    sc = sparse_cache_config(
                        num_selected_units=index_topk,
                        unit_tokens=DSA_SPARSE_UNIT_TOKENS,
                        tokens_per_block=tokens_per_block,
                        max_seq_len=max_seq_len,
                        gpu_cache_factor=offload_cfg.gpu_cache_factor,
                        max_in_flight_tokens=sparse_max_in_flight_tokens,
                        selection_id=sel_id,
                        queries_per_request=sparse_queries_per_request,
                        max_resolvable_entries=sparse_resolve_max_cache_entries,
                    )
                    if has_fp4:
                        bufs = [
                            BufferConfig(role=DataRole("key"),
                                         size=(storage_head_dim // 2) *
                                         tokens_per_block,
                                         is_sparse=True),
                            BufferConfig(role=DataRole("key_block_scale"),
                                         size=(storage_head_dim // 16) *
                                         tokens_per_block,
                                         is_sparse=True),
                        ]
                    else:
                        bufs = [
                            BufferConfig(role=DataRole("key"),
                                         size=head_dim * elem *
                                         tokens_per_block,
                                         is_sparse=True),
                        ]
                    if index_mask[layer]:
                        bufs.append(
                            BufferConfig(role=DataRole("index_key"),
                                         size=index_page,
                                         is_sparse=False))
                    layers.append(
                        AttentionLayerConfig(
                            layer_id=LayerId(local_idx),
                            buffers=bufs,
                            sliding_window_size=None,
                            num_sink_tokens=None,
                            sparse_cache=sc,
                        ))
                sparse_buf_counts = {2 if has_fp4 else 1}
                max_in_flight_units = sparse_max_in_flight_units(
                    sparse_max_in_flight_tokens, DSA_SPARSE_UNIT_TOKENS)
                query_rows = max_batch_size * sparse_queries_per_request
                scratch_bytes = (state_copies * SparseOffloadState.device_bytes(
                    max_batch_size=max_batch_size,
                    topk=index_topk,
                    max_in_flight_units=max_in_flight_units,
                    buffer_counts=sparse_buf_counts,
                    nvfp4_head_dim=(head_dim if has_fp4 else None),
                    queries_per_request=sparse_queries_per_request,
                    unit_masks=False,
                ) + state_copies * query_rows *
                                 (3 + index_topk) * torch.int32.itemsize)
            elif algorithm == "deepseek_v4":
                from ..attention.backends.sparse.deepseek_v4.cache_manager import (
                    DEEPSEEK_V4_SPARSE_RATIO, KV_CACHE_COPY_ALIGNMENT,
                    get_nvfp4_compress_residual_dim)
                from ..attention.backends.sparse.deepseek_v4.params import \
                    is_overlap_compressor
                from ..attention.backends.sparse.offload import \
                    SparseOffloadState

                head_dim = int(text_config.kv_lora_rank) + int(
                    text_config.qk_rope_head_dim)
                residual_dim = (get_nvfp4_compress_residual_dim()
                                if has_fp4 else 0)
                storage_head_dim = head_dim + residual_dim
                index_topk = int(
                    getattr(sparse_cfg, "index_topk", 2048) or 2048)
                compress_ratios = list(
                    getattr(sparse_cfg, "compress_ratios", ()))
                max_draft_len = (int(spec_config.max_draft_len)
                                 if spec_config is not None else 0)
                swa_window = int(getattr(sparse_cfg, "window_size", 0) or 0)
                v4_local_layers = list(local_layers)
                if max_draft_len > 0 and compress_ratios:
                    compress_ratios = compress_ratios + [compress_ratios[-1]
                                                         ] * (max_draft_len - 1)
                if spec_config is not None and not should_use_separate_draft_kv_cache(
                        spec_config):
                    num_spec_layers = int(get_num_spec_layers(spec_config) or 0)
                    if num_spec_layers > 0 and self._mapping.is_last_pp_rank():
                        v4_local_layers.extend(
                            range(num_hidden_layers,
                                  num_hidden_layers + num_spec_layers))
                sc = sparse_cache_config(
                    num_selected_units=index_topk,
                    unit_tokens=DEEPSEEK_V4_SPARSE_RATIO,
                    tokens_per_block=tokens_per_block,
                    max_seq_len=max_seq_len,
                    gpu_cache_factor=offload_cfg.gpu_cache_factor,
                    max_in_flight_tokens=sparse_max_in_flight_tokens,
                    queries_per_request=sparse_queries_per_request,
                    max_resolvable_entries=sparse_resolve_max_cache_entries,
                )
                compressed_tokens = tokens_per_block // DEEPSEEK_V4_SPARSE_RATIO
                elem = 1 if has_fp8 else 2
                index_dim = int(
                    getattr(sparse_cfg, "index_head_dim", 128) or 128)
                index_page = index_dim * compressed_tokens
                sparse_local_layers = [
                    layer for layer in v4_local_layers
                    if (layer < len(compress_ratios)
                        and compress_ratios[layer] == DEEPSEEK_V4_SPARSE_RATIO)
                ]
                nvfp4_padding_pages = 0
                if has_fp4 and sparse_local_layers:
                    scale_page_size = compressed_tokens * (storage_head_dim //
                                                           16)
                    page_count_alignment = KV_CACHE_COPY_ALIGNMENT // math.gcd(
                        scale_page_size, KV_CACHE_COPY_ALIGNMENT)
                    nvfp4_padding_pages = ((-len(sparse_local_layers)) %
                                           page_count_alignment)
                next_layer_id = 0
                for idx_in_sparse, layer in enumerate(sparse_local_layers):
                    if has_fp4:
                        data_page = (storage_head_dim // 2) * compressed_tokens
                        scale_page = (storage_head_dim //
                                      16) * compressed_tokens
                        bufs = [
                            BufferConfig(role=DataRole("compress"),
                                         size=data_page,
                                         is_sparse=True),
                            BufferConfig(role=DataRole("compress_scale"),
                                         size=scale_page,
                                         is_sparse=True),
                            BufferConfig(role=DataRole("indexer_compress"),
                                         size=index_page,
                                         is_sparse=False),
                        ]
                        if (nvfp4_padding_pages and idx_in_sparse
                                == len(sparse_local_layers) - 1):
                            for pad_idx in range(nvfp4_padding_pages):
                                bufs.extend([
                                    BufferConfig(role=DataRole(
                                        f"compress_padding_{pad_idx}"),
                                                 size=data_page,
                                                 is_sparse=True),
                                    BufferConfig(role=DataRole(
                                        f"compress_scale_padding_{pad_idx}"),
                                                 size=scale_page,
                                                 is_sparse=True),
                                ])
                    else:
                        bufs = [
                            BufferConfig(role=DataRole("compress"),
                                         size=head_dim * elem *
                                         compressed_tokens,
                                         is_sparse=True),
                            BufferConfig(role=DataRole("indexer_compress"),
                                         size=index_page,
                                         is_sparse=False),
                        ]
                    layers.append(
                        AttentionLayerConfig(
                            layer_id=LayerId(next_layer_id),
                            buffers=bufs,
                            sliding_window_size=None,
                            num_sink_tokens=None,
                            sparse_cache=sc,
                        ))
                    next_layer_id += 1
                if layers:
                    sparse_buf_counts = {
                        sum(b.is_sparse for b in layer.buffers)
                        for layer in layers
                    }
                    # Include non-sparse windowed lifecycles (SWA and compressor
                    # state) so SparseBatchShape counts all Batch page tables
                    # and flush ranges that the serving manager allocates.
                    non_sparse_windows: set[int] = set()
                    for layer in v4_local_layers:
                        if layer >= len(compress_ratios):
                            continue
                        ratio = compress_ratios[layer]
                        if swa_window > 0:
                            non_sparse_windows.add(swa_window + max_draft_len)
                        if ratio == DEEPSEEK_V4_SPARSE_RATIO:
                            state_factor = (2 if is_overlap_compressor(ratio)
                                            else 1)
                            non_sparse_windows.add(state_factor * ratio +
                                                   max_draft_len)
                    for window in sorted(non_sparse_windows):
                        layers.append(
                            AttentionLayerConfig(
                                layer_id=LayerId(next_layer_id),
                                buffers=[
                                    BufferConfig(role=DataRole("swa"),
                                                 size=tokens_per_block,
                                                 is_sparse=False),
                                ],
                                sliding_window_size=window,
                                num_sink_tokens=None,
                            ))
                        next_layer_id += 1
                    max_in_flight_units = sparse_max_in_flight_units(
                        sparse_max_in_flight_tokens, DEEPSEEK_V4_SPARSE_RATIO)
                    scratch_bytes = (
                        state_copies * SparseOffloadState.device_bytes(
                            max_batch_size=max_batch_size,
                            topk=index_topk,
                            max_in_flight_units=max_in_flight_units,
                            buffer_counts=sparse_buf_counts,
                            nvfp4_head_dim=(head_dim if has_fp4 else None),
                            queries_per_request=sparse_queries_per_request,
                            unit_masks=False,
                        ))
            if not layers:
                return 0
            provisional = KVCacheManagerConfig(
                tokens_per_block=tokens_per_block,
                layers=layers,
                cache_tiers=[GpuCacheTierConfig(quota=sys.maxsize)],
            )
            arena = sparse_arena_bytes(provisional, max_batch_size)
            batch = sparse_batch_shape(
                provisional.layers,
                tokens_per_block=tokens_per_block,
                max_batch_size=max_batch_size,
                max_blocks_per_seq=max_blocks_per_seq,
                max_in_flight_tokens=sparse_max_in_flight_tokens,
                queries_per_request=sparse_queries_per_request,
            )
            return arena + batch.device_bytes + scratch_bytes
        except Exception:
            return 0

    def _min_usable_kv_budget_bytes(
            self, kv_cache_config: Optional[KvCacheConfig] = None) -> int:
        """Minimum rank-local byte budget that still satisfies downstream KV managers.

        Accounts for:
        1. Minimum usable physical KV pages (``intercept + min_blocks * page_bytes``,
           scaled by ``1 / max_util_for_resume``) so V2's cross-rank token-sync
           never rounds down to a zero-byte quota and the disaggregated completion
           reservation startup clamp (when enabled) keeps room for at least one
           admissible request (including block reuse and generation headroom).
        2. Mandatory sparse KV cache offload arenas and batch buffers deducted
           before pool sizing in ``KVCacheManagerV2``.
        3. Mandatory separate-draft GPU split floors (combined fixed intercepts
           plus ``draft_kv.quota_per_request`` and one target page) when
           ``_needs_gpu_kv_cache_budget_split`` applies.

        Falls back to 1 byte on lightweight test doubles without a model engine.
        """
        if getattr(self, "_model_engine", None) is None:
            return 1
        cfg = (kv_cache_config
               if kv_cache_config is not None else self._kv_cache_config)
        try:
            kv_cost = (self._get_kv_size_per_token()
                       if cfg is self._kv_cache_config else
                       self._get_kv_size_per_token(cfg))
        except Exception:
            return 1
        tokens_per_block = max(int(getattr(self, "_tokens_per_block", 1) or 1),
                               1)
        min_blocks = 1
        # When disaggregated completion reservation clamps max_seq_len at
        # startup, _clamp_max_seq_len_to_completion_pool requires
        # (cap_blocks - int(enable_block_reuse)) * tokens_per_block - headroom > 0.
        # Under explicit GUARANTEED_NO_EVICT, the completion ledger applies the
        # resume watermark to whole physical slots: floor(float32(resume_util) * slots) >= 1.
        guaranteed_no_evict = False
        try:
            sched_cfg = getattr(getattr(self, "_llm_args", None),
                                "scheduler_config", None)
            if isinstance(sched_cfg, SchedulerConfig):
                guaranteed_no_evict = _honours_guaranteed_no_evict(sched_cfg)
        except Exception:
            guaranteed_no_evict = False

        resume_util = getattr(cfg, "max_util_for_resume", None)
        if guaranteed_no_evict:
            # Mirror KVCacheManagerV2's completion ledger requirements:
            # 1. A minimum real request (prompt_len >= 1, max_new_tokens >= 1;
            #    >= 2 output tokens when speculative decoding runs a decode step
            #    on a disaggregated generation worker) plus its generation lead
            #    (_completion_lead: gen_headroom, +tokens_per_step with overlap,
            #    +max_total_draft_tokens for generation-only requests).
            # 2. With attention DP, reserve _adp_dummy_completion_blocks before
            #    admitting any user request.
            # 3. Apply max_util_for_resume to whole physical slots so
            #    floor(float32(resume_util) * slots) - adp_dummy_blocks >= min_req_blocks.
            min_req_blocks = 1
            adp_dummy_blocks = 0
            mapping = getattr(self, "_mapping", None)
            try:
                from .kv_cache.kv_cache_manager_v2 import (
                    _get_generation_kv_capacity, _get_kv_alloc_extra_tokens)

                spec_cfg = getattr(self, "_speculative_config", None)
                _, gen_headroom = _get_generation_kv_capacity(spec_cfg,
                                                              is_draft=False)
                extra_tokens = _get_kv_alloc_extra_tokens(spec_cfg, None)
                tokens_per_step = gen_headroom - extra_tokens
                draft_tokens = tokens_per_step - 1
                has_helix = bool(
                    getattr(mapping, "has_cp_helix", lambda: False)())
                cp_size = max(int(getattr(mapping, "cp_size", 1) or 1), 1)
                ledger_tpb = (tokens_per_block *
                              cp_size if has_helix else tokens_per_block)

                lead = gen_headroom
                if tokens_per_step > 1:
                    if not getattr(self, "_disable_overlap_scheduler", False):
                        lead += tokens_per_step
                    if getattr(self, "_is_disagg", False):
                        max_draft = int(
                            getattr(spec_cfg, "max_total_draft_tokens", 0) or 0)
                        lead += max_draft
                # Smallest decoding request that executes a generation step:
                # 1 prompt token + 2 output tokens (1 transferred + 1 decoded
                # on disagg GEN, or 1 prompt + 1 output without speculation).
                min_end = 3 if (getattr(self, "_is_disagg", False)
                                and tokens_per_step > 1) else 2
                min_req_blocks = max(1, ceil_div(min_end + lead, ledger_tpb))

                if getattr(mapping, "enable_attention_dp", False):
                    prompt_tokens = max(1 + draft_tokens, 2 if has_helix else 0)
                    dummy_tokens = (prompt_tokens + extra_tokens +
                                    draft_tokens + 1 + draft_tokens)
                    adp_dummy_blocks = ceil_div(dummy_tokens, ledger_tpb)
            except Exception:
                if getattr(mapping, "enable_attention_dp", False):
                    adp_dummy_blocks = 1

            needed_admissible = min_req_blocks + adp_dummy_blocks
            if isinstance(resume_util, (int, float)) and 0 < resume_util <= 1:
                resume_util_f32 = float(np.float32(resume_util))
                while math.floor(resume_util_f32 *
                                 min_blocks) < needed_admissible:
                    min_blocks += 1
            else:
                min_blocks = max(min_blocks, needed_admissible)

        try:
            if (not guaranteed_no_evict and getattr(self, "_is_disagg", False)
                    and getattr(self, "_max_beam_width", 1) == 1 and getattr(
                        getattr(self, "_mapping", None), "pp_size", 1) == 1
                    and getattr(cfg, "host_cache_size", None) in (None, 0)
                    and not (getattr(cfg, "disk_cache_size", None) or 0)):
                from .kv_cache.kv_cache_manager_v2 import (
                    _get_generation_kv_capacity,
                    gen_completion_reservation_default)

                model = getattr(self._model_engine, "model", None)
                try:
                    model_opt_in = bool(
                        runtime_hooks_of(model).
                        disagg_gen_completion_reservation
                        if model is not None else False)
                except TypeError:
                    model_opt_in = False
                if gen_completion_reservation_default(model_opt_in):
                    _, gen_headroom = _get_generation_kv_capacity(
                        getattr(self, "_speculative_config", None),
                        is_draft=False,
                    )
                    reuse_extra = int(
                        bool(getattr(cfg, "enable_block_reuse", True)))
                    min_blocks = max(
                        min_blocks,
                        reuse_extra +
                        ceil_div(gen_headroom + 1, tokens_per_block),
                    )
        except Exception:
            pass

        page_bytes = kv_cost.slope * tokens_per_block
        target_usable = (kv_cost.intercept + min_blocks * page_bytes
                         if page_bytes > 0 else max(1, kv_cost.intercept + 1))
        if isinstance(resume_util, (int, float)) and 0 < resume_util <= 1:
            min_bytes = int(math.ceil(target_usable / resume_util))
            while int(min_bytes * resume_util) < target_usable:
                min_bytes += 1
        else:
            min_bytes = target_usable

        offload_reserved = self._estimate_sparse_offload_reserved_device_bytes()
        if offload_reserved > 0:
            min_bytes += offload_reserved

        # When build_managers will split max_gpu_total_bytes between separate
        # target and draft managers (e.g. standalone DFlash with avg_seq_len),
        # ensure the optional bounce reserve never pushes the budget below what
        # _compute_draft_budget_shares requires.
        try:
            if (self._should_create_separate_draft_kv_cache()
                    and self._needs_gpu_kv_cache_budget_split(
                        self._max_seq_len, cfg)):
                costs = self._get_target_and_draft_cache_costs(
                    cfg, include_request_cost=True)
                if costs is not None:
                    target_kv, draft_kv = costs
                    draft_min_slope = (draft_kv.quota_per_request
                                       if draft_kv.quota_per_request is not None
                                       else 0)
                    split_floor = (target_kv.intercept + draft_kv.intercept +
                                   max(draft_min_slope, 1))
                    # Ensure target also keeps at least one page if target has slope.
                    if target_kv.slope > 0:
                        target_page = target_kv.slope * tokens_per_block
                        if isinstance(resume_util,
                                      (int, float)) and 0 < resume_util <= 1:
                            target_page = int(
                                math.ceil(target_page / resume_util))
                        split_floor = max(
                            split_floor, target_kv.intercept +
                            draft_kv.intercept + draft_min_slope + target_page)
                    min_bytes = max(min_bytes, split_floor + offload_reserved)
        except Exception:
            pass

        return max(1, min_bytes)

    def _configure_helix_kv_cache_capacity(self) -> None:
        """Set the helix KV quota without profiling, for disaggregated helix and for
        aggregated helix when KV cache estimation is skipped.

        Explicit quotas pass through; otherwise fraction sizing sets
        ``max_gpu_total_bytes`` (a rank-local byte cap the manager consumes
        as-is). Setting ``max_tokens`` here would overshoot the fraction:
        the manager inflates that knob by 1 / max_util_for_resume.
        """
        if (self._kv_cache_config.max_tokens is not None
                and self._kv_cache_config.max_tokens <= 0):
            raise ValueError(
                "Helix CP: kv_cache_config.max_tokens must be positive when "
                f"set, got {self._kv_cache_config.max_tokens}.")
        if (self._kv_cache_config.max_gpu_total_bytes or 0) > 0 or \
                (self._kv_cache_config.max_tokens or 0) > 0:
            logger.info("Helix CP: skipping KV cache capacity profiling; using "
                        "the explicitly configured quota.")
            return
        fraction = self._kv_cache_config.free_gpu_memory_fraction
        default_fraction = KvCacheConfig.model_fields[
            "free_gpu_memory_fraction"].default
        if fraction == default_fraction and not self._is_disagg:
            fraction = _HELIX_AGG_FREE_GPU_MEMORY_FRACTION
            logger.warning(
                "Helix CP (aggregated): KV cache estimation is skipped, so "
                f"the default free_gpu_memory_fraction {default_fraction} is "
                f"lowered to {fraction} to leave room for prefill "
                "activations. Set kv_cache_config.max_tokens or "
                "max_gpu_total_bytes to override.")
        free_mem, _total = torch.cuda.mem_get_info()
        bounce_reserve = get_kv_cache_bounce_reserve_bytes(
            self._cache_transceiver_config)
        effective_bounce_reserve = 0
        if bounce_reserve > 0:
            min_usable_bytes = self._min_usable_kv_budget_bytes()
            budget_with_bounce = int((free_mem - bounce_reserve) * fraction)
            if bounce_reserve < free_mem and budget_with_bounce >= min_usable_bytes:
                effective_bounce_reserve = bounce_reserve
                logger.info(
                    f"Helix CP: reserving {bounce_reserve / GB:.2f} GiB for "
                    "the NIXL transfer-agent bounce buffer.")
            else:
                logger.warning(
                    "Helix CP: skipping optional NIXL bounce reserve "
                    f"({bounce_reserve / GB:.2f} GiB) because it would leave "
                    f"insufficient KV cache budget ({budget_with_bounce} B < "
                    f"{min_usable_bytes} B, free_mem={free_mem / GB:.2f} GiB); "
                    "the transfer agent falls back to standard per-descriptor "
                    "NIXL when the bounce arena does not fit.")
        budget_bytes = int((free_mem - effective_bounce_reserve) * fraction)
        if budget_bytes <= 0:
            raise ValueError(
                "Helix CP: fraction-based KV sizing found no usable free "
                f"memory (free_mem={free_mem} B); set "
                "kv_cache_config.max_tokens or max_gpu_total_bytes.")
        logger.warning(
            "Helix CP: sizing the KV cache without profiling as fraction "
            f"{fraction} of (free_mem={free_mem} B - "
            f"bounce_reserve={effective_bounce_reserve} B) -> "
            f"max_gpu_total_bytes={budget_bytes} (rank-local byte cap; the "
            "manager min-syncs across ranks and converts to global tokens). "
            "Set kv_cache_config.max_tokens or max_gpu_total_bytes to "
            "override.")
        self._kv_cache_config.max_gpu_total_bytes = budget_bytes

    def configure_kv_cache_capacity(
        self,
        py_executor: PyExecutor = None,
        *,
        preserve_kv_cache_managers: bool = False,
    ) -> None:
        """Perform KV cache capacity estimation and update ``kv_cache_config``.

        NOTE: for VSWA case, we calculate and set kv cache memory instead of using max_tokens in kv_cache_config.

        Args:
            py_executor: Profiling executor used for memory estimation, if any.
            preserve_kv_cache_managers: When True, keep KV cache managers alive
                during ``py_executor.release_resources()`` so the caller can
                expand them in place instead of rebuilding.
        """
        mapping = self._mapping

        # Aggregated helix sizes from the measured peak once the estimation
        # executor has run. Disaggregated helix, and runs that skip estimation,
        # keep the fraction sizing.
        profiled = py_executor is not None and not self._skip_est
        if mapping.has_cp_helix() and (not profiled or self._is_disagg):
            if not self._is_kv_cache_manager_v2:
                # The helix sizing below emits V2 ledger (global) quotas;
                # V1 reads max_tokens as rank-local. Reject explicitly.
                raise NotImplementedError(
                    "TRTLLM_SKIP_KV_CACHE_ESTIMATION with helix CP requires "
                    "the V2 KV cache manager "
                    "(kv_cache_config.use_kv_cache_manager_v2=True).")
            self._configure_helix_kv_cache_capacity()
            return
        assert not _cp_splits_kv(mapping) or mapping.has_cp_helix()

        fraction = self._kv_cache_config.free_gpu_memory_fraction

        torch.cuda.empty_cache()
        if not self._profile_sparse_decode:
            torch.cuda.reset_peak_memory_stats()
        end, total_gpu_memory = torch.cuda.mem_get_info()
        total_used_bytes = total_gpu_memory - end
        model_bytes = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        encoder_profile_output = (self._encoder_profile_output
                                  if py_executor is not None
                                  and not self._skip_est else None)
        profiled_output_bytes = (encoder_profile_output.numel() *
                                 encoder_profile_output.element_size()
                                 if encoder_profile_output is not None else 0)
        model_weights_bytes = (self._decode_profile_start_bytes
                               if profiled and self._profile_sparse_decode else
                               model_bytes - profiled_output_bytes)
        logger.info(
            f"Memory used after loading model weights (inside torch) in memory usage profiling: {model_weights_bytes / (GB):.2f} GiB"
        )
        logger.info(
            f"Device memory outside torch allocations before KV sizing: {max(total_used_bytes - model_bytes, 0) / GB:.2f} GiB"
        )

        bounce_reserve = 0
        if profiled:
            if self._profile_sparse_decode:
                # The profiling executor has already autotuned and captured the decode
                # graphs against its temporary cache. A context request cannot run here.
                # Its manager is a sparse offload subclass of KVCacheManagerV2, which
                # can_reuse_kv_cache_manager_after_estimation never keeps for an
                # in-place expansion, so the branch always releases it.
                assert not preserve_kv_cache_managers, (
                    "a sparse-decode profiling run cannot keep its KV cache manager"
                )
                torch_peak_memory = torch.cuda.max_memory_allocated()
                torch_used_bytes = model_bytes
                manager = py_executor.kv_cache_manager
                assert isinstance(manager, KVCacheManagerV2)
                allocated_bytes = manager.get_sparse_offload_device_bytes()
                py_executor.release_resources()
            else:
                self.release_encoder_profile_output()
                py_executor.set_gather_responses(True)
                origin_iter_stats = py_executor.enable_iter_perf_stats
                py_executor.enable_iter_perf_stats = False
                req_ids = []
                if py_executor.dist.mapping.rank == 0:
                    req_ids = py_executor.enqueue_requests(self._dummy_reqs)
                req_ids = py_executor.dist.broadcast(req_ids, root=0)
                warmup = ExitStack()
                warmup.enter_context(py_executor.warmup_scope())
                py_executor.start_worker()
                try:
                    responses = py_executor.await_responses(req_ids)
                    for response_or_list in responses:
                        response_list = [response_or_list] if isinstance(
                            response_or_list,
                            ExecutorResponse) else response_or_list
                        for response in response_list:
                            if response.has_error():
                                raise RuntimeError(response.error_msg)

                    # The encoder transient and text-only activations do not
                    # coexist; model_bytes already includes the retained output.
                    torch_peak_memory = max(
                        torch.cuda.memory_stats()["allocated_bytes.all.peak"],
                        model_bytes + self._encoder_transient_bytes)

                    # Release before measuring current usage so the retained
                    # embeddings count toward the peak but not the steady state.
                    encoder_profile_output = None

                    # Clear the caching allocator before measuring the current memory usage
                    torch.cuda.empty_cache()
                    end, total_gpu_memory = torch.cuda.mem_get_info()
                    torch_used_bytes = torch.cuda.memory_stats(
                    )["allocated_bytes.all.current"]
                finally:
                    # Redundant on the success path, but a failed dummy run would
                    # otherwise keep the profiling embeddings alive through
                    # teardown -- exactly when memory is already scarce.
                    encoder_profile_output = None
                    # get kv cache stats for both model and draft model
                    kv_stats = py_executor.resource_manager.resource_managers.get(
                        ResourceManagerType.KV_CACHE_MANAGER
                    ).get_kv_cache_stats()
                    # Get draft KV cache stats if present (one-model mode with a separate draft KV cache)
                    draft_kv_cache_manager = py_executor.resource_manager.resource_managers.get(
                        ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
                    kv_stats_draft = draft_kv_cache_manager.get_kv_cache_stats(
                    ) if draft_kv_cache_manager is not None else None

                    # get total allocated bytes
                    allocated_bytes = kv_stats.allocated_bytes + (
                        kv_stats_draft.allocated_bytes
                        if kv_stats_draft is not None else 0)
                    warmup.close()
                    if preserve_kv_cache_managers:
                        py_executor.release_resources(
                            preserve_kv_cache_managers=True)
                    else:
                        py_executor.release_resources()
                    py_executor.enable_iter_perf_stats = origin_iter_stats
                    py_executor.set_gather_responses(False)

                total_used_bytes = total_gpu_memory - end
            activation_bytes = torch_peak_memory - model_weights_bytes
            extra_cost = max(total_used_bytes - torch_used_bytes, 0)
            peak_memory = torch_peak_memory + extra_cost
            logger.info(
                f"Memory dynamically allocated during inference (inside torch) in memory usage profiling: {activation_bytes / (GB):.2f} GiB"
            )
            logger.info(
                f"Memory used outside torch (e.g., NCCL and CUDA graphs) in memory usage profiling: {extra_cost / (GB):.2f} GiB"
            )

        else:
            peak_memory = total_used_bytes
            allocated_bytes = 0
            activation_bytes = 0
            # No profiling run: create_kv_cache_transceiver() allocates the
            # bounce buffer after KV cache sizing (on the profiled path the
            # sizing executor's transceiver already holds the bounce arena
            # during mem_get_info(), so extra_cost includes it). Deferred below
            # until mandatory reserves are added so the optional bounce reserve
            # never drives the budget non-positive.
            bounce_reserve = get_kv_cache_bounce_reserve_bytes(
                self._cache_transceiver_config)

        multimodal_encoder_memory_reserve = (
            self._get_multimodal_encoder_memory_reserve(
                profiled_output_bytes=profiled_output_bytes))
        peak_memory += multimodal_encoder_memory_reserve
        if multimodal_encoder_memory_reserve > 0:
            mem_gb = multimodal_encoder_memory_reserve / GB
            logger.info(
                f"Reserving {mem_gb:.2f} GiB for multimodal encoder memory "
                "not materialized by the profiling run.")

        # The estimation KV manager lowers _max_seq_len to what its small pool
        # fits. Under aggregated helix that pool holds less than one
        # full-length sequence per rank, yet serving restores the configured
        # length, so the reserves are sized for it; sizing them from the
        # lowered value would under-admit context. Other deployments size them
        # for the length estimation settled on.
        agg_helix = self._is_agg_helix
        reserve_max_seq_len = (self._unification_max_seq_len
                               if agg_helix else self._max_seq_len)
        fixed_workspace_reserve = get_attention_workspace_fixed_bytes(
            self._model_engine.model.model_config,
            self._mapping,
            max_batch_size=self._max_batch_size,
            max_num_tokens=self._max_num_tokens,
            max_seq_len=reserve_max_seq_len,
            enable_cuda_graph=self._llm_args.cuda_graph_config is not None,
        )
        # A decode arena can first appear after the peak prefill step. Reserve
        # its full capacity for coexistence with the profiled transient peak.
        peak_memory += fixed_workspace_reserve
        if fixed_workspace_reserve:
            logger.info(
                f"Reserving {fixed_workspace_reserve / GB:.2f} GiB for capacity-sized "
                "attention workspace across serving steps.")

        penalty_workspace_reserve = self._get_penalty_workspace_reserve(
            py_executor)
        peak_memory += penalty_workspace_reserve
        if penalty_workspace_reserve:
            logger.info(
                f"Reserving {penalty_workspace_reserve / GB:.2f} GiB for the penalty "
                "workspace of the overlap-headroom seats, which is allocated on "
                "the first penalized request.")

        drafter_reserve = self._get_context_kv_only_drafter_reserve(fraction)
        indexer_workspace_memory = (get_indexer_mqa_logits_workspace_bytes(
            self._max_num_tokens, reserve_max_seq_len) if getattr(
                self._sparse_attention_config, "algorithm", None)
                                    == "deepseek_v4" else 0)
        profiled_forward = py_executor is not None and not self._skip_est
        # Chunk-aware profiling already prices the backend's complete cached-KV staging peak.
        profiled_mla_chunks = (profiled_forward
                               and self._mla_chunked_profile_length is not None)
        # A decode-only worker never runs the context-MLA gather.
        w_bytes_per_token = (0 if profiled_mla_chunks
                             or is_decode_only(self._sparse_attention_config)
                             else get_attention_workspace_bytes_per_token(
                                 self._model_engine.model.model_config,
                                 self._mapping))
        workspace_is_chunked_prefill_bounded = True
        if w_bytes_per_token > 0:
            workspace_is_chunked_prefill_bounded = (
                get_attention_workspace_is_chunked_prefill_bounded(
                    self._model_engine.model.model_config))
        kv_len_cap = get_mla_context_workspace_kv_len_cap(
            self._kv_cache_config,
            self._max_batch_size,
            self._max_num_tokens,
            reserve_max_seq_len,
            self._llm_args.enable_chunked_prefill,
            workspace_is_chunked_prefill_bounded,
            chunked_workspace_profiled=profiled_mla_chunks,
            # Chunk-aware profiling is SM100+ only. Preserve Hopper's existing
            # backend-declared policy rather than adding a new reserve/cap to
            # its dense full-gather path just because it cannot profile chunks.
            require_chunked_workspace_profile=(
                w_bytes_per_token > 0 and self._llm_args.enable_chunked_prefill
                and get_sm_version() >= 100))
        # Estimation uses inferred pool sizing; the final manager uses the
        # user-provided configuration. Restore before sizing the downstream
        # manager floor so get_cache_quota_per_request sees the user's
        # pool_ratio / avg_seq_len.
        self._kv_cache_config.pool_ratio = self._pool_ratio_in
        self._kv_cache_config.avg_seq_len = self._avg_seq_len_in

        ctx_mla_floor = 0
        kv_cost_for_floor: Optional[CacheCost] = None
        min_ws_tokens = 0
        if not profiled and bounce_reserve > 0 and w_bytes_per_token > 0 and kv_len_cap:
            kv_cost_for_floor = self._get_kv_size_per_token()
            model_config = self._model_engine.model.model_config
            min_ws_tokens = get_attention_workspace_min_tokens(
                model_config,
                self._mapping,
                max_num_tokens=self._max_num_tokens,
                runtime_features=self._model_engine.attn_runtime_features)
            ctx_mla_floor = (kv_cost_for_floor.intercept +
                             w_bytes_per_token * max(0, min_ws_tokens))

        if not profiled and bounce_reserve > 0:
            # The bounce arena is optional (maybeInitBounce falls back to
            # standard per-descriptor NIXL on allocation failure). Only apply
            # the reserve when it still leaves room for mandatory post-fraction
            # workspaces (drafter, DeepSeek-V4 indexer, context-MLA floor) plus
            # the downstream KV manager's mandatory floors (usable KV page,
            # sparse-offload arenas/buffers, separate-draft quota split), so it
            # never displaces mandatory memory or blocks an otherwise viable
            # worker.
            remaining_without_bounce = (total_gpu_memory - peak_memory +
                                        allocated_bytes)
            remaining_with_bounce = remaining_without_bounce - bounce_reserve
            budget_after_mandatory = (int(remaining_with_bounce * fraction) -
                                      drafter_reserve -
                                      indexer_workspace_memory)
            min_usable_bytes = self._min_usable_kv_budget_bytes(
                self._kv_cache_config)
            mla_reserve_with_bounce = 0.0
            mla_fits = budget_after_mandatory > ctx_mla_floor
            if mla_fits and kv_cost_for_floor is not None and w_bytes_per_token > 0 and kv_len_cap:
                try:
                    mla_reserve_with_bounce, _ = (
                        get_mla_context_workspace_reserve(
                            budget_after_mandatory,
                            kv_cost_for_floor.slope,
                            w_bytes_per_token,
                            kv_len_cap,
                            fixed_bytes=kv_cost_for_floor.intercept,
                            min_workspace_tokens=min_ws_tokens,
                            profiled_workspace_tokens=0,
                        ))
                except ResourceError:
                    mla_fits = False
            post_mla_budget = int(budget_after_mandatory -
                                  mla_reserve_with_bounce)
            if mla_fits and post_mla_budget >= min_usable_bytes:
                peak_memory += bounce_reserve
                logger.info(
                    f"Reserving {bounce_reserve / GB:.2f} GiB for the NIXL "
                    "transfer-agent bounce buffer allocated after KV cache sizing."
                )
            else:
                logger.warning(
                    "Skipping optional NIXL bounce reserve "
                    f"({bounce_reserve / GB:.2f} GiB) because it would leave "
                    "insufficient KV cache budget after mandatory reserves "
                    f"({max(remaining_without_bounce, 0) / GB:.2f} GiB "
                    "available before fraction); the transfer agent falls back "
                    "to standard per-descriptor NIXL when the bounce arena does "
                    "not fit.")

        # calculate max memory from peak memory and free gpu memory fraction
        before_fraction, fraction_budget = self._cal_max_memory(
            peak_memory, total_gpu_memory, fraction, allocated_bytes)
        kv_cache_max_memory = fraction_budget
        if drafter_reserve > 0:
            budget_before = kv_cache_max_memory
            kv_cache_max_memory = int(budget_before - drafter_reserve)
            logger.info(
                f"Reserving {drafter_reserve / GB:.2f} GiB of PyTorch headroom for the "
                f"context-KV-only drafter's resident tensors: KV cache budget "
                f"{budget_before / GB:.2f} -> {kv_cache_max_memory / GB:.2f} GiB."
            )

        # Memory taken out of the KV cache budget for workspaces the
        # profiling run does not allocate.
        indexer_reserve = 0
        if indexer_workspace_memory > 0:
            budget_before = kv_cache_max_memory
            workspace_reserve = get_indexer_mqa_logits_workspace_reserve(
                budget_before, indexer_workspace_memory)
            if workspace_reserve > 0:
                kv_cache_max_memory = int(budget_before - workspace_reserve)
                indexer_reserve = workspace_reserve
                logger.info(
                    f"Reserving {workspace_reserve / (GB):.2f} GiB for the DeepSeek-V4 Indexer MQA "
                    f"logits workspace (workspace cap {indexer_workspace_memory / (GB):.2f} GiB): KV cache "
                    f"budget {budget_before / (GB):.2f} -> {kv_cache_max_memory / (GB):.2f} GiB."
                )

        floor_error = None
        budget_before = kv_cache_max_memory
        workspace_reserve = 0
        local_cap = _NO_CTX_MLA_KV_LEN_CAP
        reserve_kwargs = None
        k_bytes_per_token = 0
        if w_bytes_per_token > 0 and kv_len_cap:
            kv_cost = self._get_kv_size_per_token()
            k_bytes_per_token = kv_cost.slope
            if agg_helix:
                # The cap counts global attended tokens; Helix stores each
                # token's KV on one CP rank, so a global token costs this rank
                # 1/cp of the rank-local slope. The fixed cost stays rank-local.
                k_bytes_per_token /= mapping.cp_size
            # The common-token split already covers any single request that fits beside the
            # fixed KV cost. Only the backend's staging layout can impose a larger floor.
            model_config = self._model_engine.model.model_config
            min_workspace_tokens = get_attention_workspace_min_tokens(
                model_config,
                self._mapping,
                max_num_tokens=self._max_num_tokens,
                runtime_features=self._model_engine.attn_runtime_features)
            profiled_tokens = get_attention_workspace_profiled_tokens(
                model_config,
                profiled_prompt_len=self._profiled_prompt_len
                if profiled_forward else 0,
                max_num_tokens=self._max_num_tokens,
                max_batch_size=self._max_batch_size)
            reserve_kwargs = dict(fixed_bytes=kv_cost.intercept,
                                  min_workspace_tokens=min_workspace_tokens,
                                  profiled_workspace_tokens=profiled_tokens)
            try:
                workspace_reserve, self._fp8_ctx_mla_kv_len_cap = (
                    get_mla_context_workspace_reserve(budget_before,
                                                      k_bytes_per_token,
                                                      w_bytes_per_token,
                                                      kv_len_cap,
                                                      **reserve_kwargs))
            except ResourceError as error:
                floor_error = error
            if self._fp8_ctx_mla_kv_len_cap is not None:
                local_cap = self._fp8_ctx_mla_kv_len_cap
            elif budget_before <= 0:
                # The reserve applies but no KV cache budget is left for it.
                local_cap = 0
        if _any_rank_failed(floor_error is not None, self._mapping):
            raise floor_error or ResourceError(
                "The context-MLA workspace or fixed KV cost leaves no variable KV cache budget on another "
                "rank; see that rank's error.")
        if agg_helix:
            # Aggregated helix ranks schedule independently but must admit the
            # same context batches, so they agree on the smallest cap. Every
            # rank calls this collective exactly once, even when it needs no
            # reserve, so no rank waits on a call the others skip. A rank
            # without a cap does not limit the others, and the result is
            # uncapped only when no rank has a cap. A rank without budget
            # sends 0, so every rank fails startup together.
            cap = py_executor.dist.allreduce(local_cap, op=ReduceOp.MIN)
            if cap <= 0:
                raise RuntimeError(
                    "Aggregated Helix context parallelism: at least one rank "
                    "cannot fit the context-MLA attention workspace in its KV "
                    "cache budget. Lower max_num_tokens or max_batch_size, or "
                    "raise kv_cache_config.free_gpu_memory_fraction.")
            if cap >= _NO_CTX_MLA_KV_LEN_CAP:
                self._fp8_ctx_mla_kv_len_cap = None
            elif cap != local_cap and reserve_kwargs is not None:
                # Another rank admits fewer tokens: reserve only the staging
                # that the agreed cap needs on this rank.
                workspace_reserve, self._fp8_ctx_mla_kv_len_cap = (
                    get_mla_context_workspace_reserve(budget_before,
                                                      k_bytes_per_token,
                                                      w_bytes_per_token,
                                                      int(cap),
                                                      **reserve_kwargs))
            else:
                self._fp8_ctx_mla_kv_len_cap = int(cap)
        if reserve_kwargs is not None:
            min_workspace_tokens = reserve_kwargs["min_workspace_tokens"]
            profiled_tokens = reserve_kwargs["profiled_workspace_tokens"]
            if workspace_reserve > 0:
                kv_cache_max_memory = int(budget_before - workspace_reserve)
                floor_description = (
                    f", staging floor {min_workspace_tokens} tokens less "
                    f"{profiled_tokens} tokens already in the measured peak"
                    if min_workspace_tokens > 0 else "")
                logger.info(
                    f"Reserving {workspace_reserve / (GB):.2f} GiB for the context-MLA attention "
                    f"workspace (w={w_bytes_per_token} B/token{floor_description}, "
                    f"admitting up to {self._fp8_ctx_mla_kv_len_cap} tokens of "
                    f"summed attended KV): KV cache budget {budget_before / (GB):.2f} -> "
                    f"{kv_cache_max_memory / (GB):.2f} GiB.")
            cap_at_floor = _resolve_mla_context_workspace_kv_len_cap(
                self._max_batch_size, self._max_num_tokens, self._max_seq_len,
                min_workspace_tokens)
            if (self._kv_cache_config.fp8_context_mla_kv_len_cap is not None
                    and cap_at_floor > kv_len_cap):
                reserve_at_floor, _ = get_mla_context_workspace_reserve(
                    budget_before, k_bytes_per_token, w_bytes_per_token,
                    cap_at_floor, **reserve_kwargs)
                additional_reserve = (int(budget_before - workspace_reserve) -
                                      int(budget_before - reserve_at_floor))
                logger.warning(
                    "kv_cache_config.fp8_context_mla_kv_len_cap resolves to "
                    f"{kv_len_cap} tokens, below the context-MLA workspace floor of "
                    f"{min_workspace_tokens} tokens from max_num_tokens: the reserve covers the "
                    f"floor, and the scheduler still admits at most {self._fp8_ctx_mla_kv_len_cap} tokens. "
                    f"Raising the configured cap to {min_workspace_tokens} tokens would resolve to "
                    f"{cap_at_floor} tokens and reserve "
                    f"{additional_reserve} additional bytes on this rank.")

        before_limits = kv_cache_max_memory

        # NOTE:
        # For KVCacheManager, KvCacheCreator currently controls capacity using two parameters in KVCacheConfig:
        #   • max_tokens
        #   • max_gpu_total_bytes
        # For KVCacheManagerV2, KvCacheCreator controls capacity using max_gpu_total_bytes only.
        # This leaves max_tokens as a user-defined constraint.

        # ---------------------------handle max_tokens---------------------------------
        if self._is_kv_cache_manager_v2:
            # KVCacheManagerV2 doesn't rely on max_tokens to control capacity, so restore user provided value
            self._kv_cache_config.max_tokens = self._max_kv_tokens_in
        else:
            # handle user provided max_tokens
            if self._max_kv_tokens_in is not None:
                # raise error if it is VSWA case
                is_vswa = uses_vswa_kv_cache_layout(
                    self._kv_cache_config.max_attention_window)

                # raise error if it is VSWA case
                if is_vswa:
                    logger.warning(
                        "max_tokens should not be set for VSWA case as it is ambiguous concept for VSWA."
                    )
                # calculate max memory from max_tokens
                kv_size_per_token = self._get_kv_size_per_token()
                kv_cache_max_memory_from_max_tokens = (
                    kv_size_per_token.bytes_for_tokens(self._max_kv_tokens_in))
                kv_cache_max_memory = min(kv_cache_max_memory,
                                          kv_cache_max_memory_from_max_tokens)
                logger.info(
                    f"max_tokens={self._max_kv_tokens_in} is provided. It limits max memory to {kv_cache_max_memory_from_max_tokens / (GB):.2f} GiB. "
                    f"New max_memory is set to {kv_cache_max_memory / (GB):.2f} GiB"
                )
            # For KvCacheManager, its logic still relies on max_tokens to control capacity
            self._kv_cache_config.max_tokens = (self._get_kv_size_per_token(
            ).tokens_for_budget(kv_cache_max_memory))
        # ---------------------------handle max_tokens---------------------------------

        # ---------------------------handle max_gpu_total_bytes---------------------------------
        # if user provided max_gpu_total_bytes, set max memory from max_gpu_total_bytes
        if (self._max_gpu_total_bytes_in is not None
                and self._max_gpu_total_bytes_in > 0):
            kv_cache_max_memory = min(kv_cache_max_memory,
                                      self._max_gpu_total_bytes_in)
            logger.info(
                f"max_gpu_total_bytes={self._max_gpu_total_bytes_in / (GB):.2f} GiB is provided. New max memory is {kv_cache_max_memory / (GB):.2f} GiB"
            )

        logger.info(
            f"Estimated max memory in KV cache : {kv_cache_max_memory / (GB):.2f} GiB"
        )
        # set max_gpu_total_bytes
        self._kv_cache_config.max_gpu_total_bytes = kv_cache_max_memory
        if profiled:
            budget = monitor_startup.KvSizingBudget(
                device_total=total_gpu_memory,
                torch_peak=torch_peak_memory,
                outside_torch=extra_cost,
                temporary_kv=allocated_bytes,
                encoder=multimodal_encoder_memory_reserve,
                attention=fixed_workspace_reserve,
                penalty=penalty_workspace_reserve,
                fraction=fraction,
                before_fraction=before_fraction,
                fraction_budget=fraction_budget,
                before_limits=before_limits,
                drafter=drafter_reserve,
                indexer=indexer_reserve,
                context_mla=budget_before - before_limits,
                final_budget=kv_cache_max_memory,
            )
            monitor_startup.record_memory_plan(budget.non_kv_peak,
                                               activation_bytes, budget)
        if isinstance(self._profiling_stage_data, dict):
            self._profiling_stage_data["activation_bytes"] = activation_bytes
        # ---------------------------handle max_gpu_total_bytes---------------------------------

    def _create_kv_cache_manager(
        self,
        estimating_kv_cache: bool = False,
        kv_cache_config_override: Optional[KvCacheConfig] = None,
        cold_page_codec_provider: Optional[object] = None,
        remote_donor: Optional["RemoteMemDonor"] = None,
    ) -> KVCacheManager:
        if getattr(self._llm_args, "enable_locality_domains",
                   False) and self._sparse_attention_config is not None:
            raise ValueError(
                "enable_locality_domains does not support sparse attention (algorithm "
                f"{getattr(self._sparse_attention_config, 'algorithm', None)!r}); only dense "
                "and MLA attention are partitioned per locality domain.")
        mapping = self._mapping
        assert self._model_engine.model.model_config.is_generation, "Only construct KV cache for generation models."
        kv_cache_config = (kv_cache_config_override if kv_cache_config_override
                           is not None else self._kv_cache_config)
        kv_cache_manager_cls = self._get_model_kv_cache_manager_cls(
            kv_cache_config)

        # When using separate draft KV cache in one-model speculative decoding,
        # use layer_mask to include only target layers. The draft layers should
        # only be in the separate draft KV cache manager.
        # We still pass spec_config so that num_extra_kv_tokens is calculated.
        spec_dec_layer_mask = None
        draft_specs = self._get_embedded_draft_layer_specs()
        if self._should_create_separate_draft_kv_cache() or draft_specs:
            num_target_layers = self._model_engine.model.model_config.pretrained_config.num_hidden_layers
            spec_dec_layer_mask = [True] * num_target_layers

        estimating_kv_cache = estimating_kv_cache and not self._skip_est
        unified_layer_specs = None
        shared_draft_block_width = None
        managed_kwargs = {}
        if not draft_specs:
            placement = self._standalone_draft_placement()
            self._check_shared_draft_kv_request()
            if placement == "managed":
                managed_kwargs = self._unified_draft_cache_kwargs
            elif placement == "appended":
                unified_layer_specs = self._build_unified_dflash_layer_specs(
                    kv_cache_config)
                shared_draft_block_width = self._unified_drafter_block_width()
                logger.info(
                    f"{self._unified_drafter_name()}: target and draft KV layers "
                    "share one KV cache manager "
                    f"({len(unified_layer_specs)} layers, disagg={self._is_disagg})."
                )
            elif (self._is_disagg
                  and os.environ.get("TRTLLM_DISAGG_SHARED_DRAFT_KV")
                  in ("1", "auto")):
                logger.info(
                    f"TRTLLM_DISAGG_SHARED_DRAFT_KV="
                    f"{os.environ['TRTLLM_DISAGG_SHARED_DRAFT_KV']} resolved to a "
                    f"separate draft KV cache, because {self._dflash_unify_blocker()}."
                )
        hooks = runtime_hooks_of(self._model_engine.model)
        kv_cache_manager = _create_kv_cache_manager(
            model_engine=self._model_engine,
            kv_cache_manager_cls=kv_cache_manager_cls,
            mapping=mapping,
            kv_cache_config=kv_cache_config,
            tokens_per_block=self._tokens_per_block,
            max_seq_len=self._max_seq_len,
            max_batch_size=self._max_batch_size,
            gen_preemption_headroom=self._gen_preemption_headroom,
            gen_completion_reservation=hooks.disagg_gen_completion_reservation,
            numa_local_pinned_buffers=hooks.numa_local_pinned_buffers,
            spec_config=self._speculative_config,
            sparse_attention_config=self._sparse_attention_config,
            max_num_tokens=self._max_num_tokens,
            max_beam_width=self._max_beam_width,
            kv_connector_manager=self._kv_connector_manager,
            estimating_kv_cache=estimating_kv_cache,
            enable_kv_cache_stats=self._enable_kv_cache_stats()
            and not estimating_kv_cache,
            execution_stream=self._execution_stream,
            enable_locality_domains=getattr(self._llm_args,
                                            "enable_locality_domains", False),
            layer_mask=spec_dec_layer_mask,
            is_disagg=self._is_disagg,
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            kv_events_config=None if estimating_kv_cache else
            self._llm_args.kv_cache_config.kv_events_config,
            cold_page_codec_provider=cold_page_codec_provider,
            joint_kv_cache_reuse=self._joint_kv_cache_reuse,
            layer_specs=draft_specs or unified_layer_specs,
            shared_draft_block_width=shared_draft_block_width,
            remote_donor=remote_donor,
            enable_cuda_graph=self._enable_cuda_graph,
            guaranteed_no_evict=(issubclass(kv_cache_manager_cls,
                                            KVCacheManagerV2)
                                 and not estimating_kv_cache
                                 and self._target_guarantees_no_evict()),
            **managed_kwargs,
        )
        if self._kv_cache_manager_v2_flag("requires_unified_layer_specs"):
            with ExitStack() as rollback:
                rollback.callback(kv_cache_manager.shutdown)
                if not isinstance(kv_cache_manager, KVCacheManagerV2):
                    raise ValueError("Unified layer specs need a V2 manager")
                if not unified_layer_specs:
                    raise ValueError(
                        "Missing unified target and draft KV layers")
                kv_cache_manager.bind_unified_layer_specs()
                if self._is_disagg:
                    kv_cache_manager.draft_layers_reshard_across_tp = (
                        self._can_reshard_mixed_draft_kv(unified_layer_specs))
                rollback.pop_all()
        _arm_kv_cache_fast_paths(kv_cache_manager, self._model_engine.model)

        if kv_cache_manager is not None:
            # When SWA lowers max_seq_len, resize the prefill probe to fit.
            if (not self._skip_est and not self._profile_sparse_decode
                    and kv_cache_manager.max_seq_len < self._max_seq_len):
                self._dummy_reqs = self._create_dummy_context_requests(
                    max(
                        1, self._net_max_seq_len - 1 -
                        (self._max_seq_len - kv_cache_manager.max_seq_len)))
            self._max_seq_len = kv_cache_manager.max_seq_len

        return kv_cache_manager

    def _get_embedded_draft_layer_specs(self) -> tuple[KVCacheLayerSpec, ...]:
        """Describe the context KV read by the embedded CSA2 DSpark drafter."""
        if getattr(getattr(self, "_sparse_attention_config", None), "algorithm",
                   None) != "csa2":
            return ()
        spec = self._speculative_config
        if (spec is None or not _is_dspark_config(spec)
                or not spec.draft_is_embedded_in_target):
            return ()
        if not self._is_kv_cache_manager_v2:
            raise ValueError(
                "Embedded CSA2 DSpark requires KV cache manager V2")
        if not self._kv_cache_manager_cls.accepts_appended_draft_layers():
            raise ValueError(
                "The target KV cache manager cannot hold draft layers")
        model = get_speculative_model(self._model_engine.model)
        first_layer = model.model_config.pretrained_config.num_hidden_layers
        draft = model.draft_model
        return draft.managed_context_layer_specs(first_layer,
                                                 self._tokens_per_block)

    def _target_guarantees_no_evict(self) -> bool:
        """Whether the target KV cache manager reserves completion capacity.

        GUARANTEED_NO_EVICT reserves only the target pool, so a deployment with
        another pool that grows per request keeps MAX_UTILIZATION. Layouts the
        target manager itself cannot reserve (recurrent or windowed layers,
        among others) fall back in the manager.
        """
        if not _honours_guaranteed_no_evict(
                getattr(self._llm_args, "scheduler_config", None)):
            return False
        if self._should_create_separate_draft_kv_cache():
            unsupported = "a separate draft KV cache pool"
        elif self._is_encoder_decoder():
            unsupported = "a cross-attention KV cache pool"
        else:
            return True
        logger.warning(
            f"GUARANTEED_NO_EVICT is not supported with {unsupported}; "
            "KV cache manager v2 schedules with MAX_UTILIZATION instead.")
        return False

    def _standalone_draft_placement(
            self) -> Optional[Literal["managed", "appended"]]:
        """How the target stores standalone draft layers, or None if it does not.

        Model-declared draft pages take precedence over generic appended layers
        for both sizing and allocation.
        """
        if self._unified_draft_cache_kwargs:
            return "managed"
        if self._should_unify_dflash_kv_cache():
            return "appended"
        return None

    def _should_create_separate_draft_kv_cache(self) -> bool:
        """
        Check if we need a separate draft KV cache manager for one-model mode.
        Returns True if the speculative config has use_separate_draft_kv_cache=True.

        Note: For MTP, _draft_config may be None since MTP layers are embedded
        in the target model and don't produce a separate ModelConfig. We fall
        back to the target model's config via _get_effective_draft_config().
        """
        if self._speculative_config is None:
            # No drafter at all, so there is nothing to give a manager to.
            return False
        spec_dec_mode = self._speculative_config.spec_dec_mode
        if self._standalone_draft_placement() is not None:
            return False
        # Narrower than is_external_drafter(): PARD and DRAFT_TARGET_ONE_MODEL
        # never reach the arena this carve-out exists for.
        is_standalone_drafter = (spec_dec_mode.is_dflash()
                                 or spec_dec_mode.is_dspark())
        if self._mapping.enable_attention_dp and not is_standalone_drafter:
            # This bail suits MTP, whose draft layers are target-shaped and
            # appendable to the target pool. A standalone drafter has nothing to
            # append, so it would be stranded on the private arena instead.
            logger.info(
                "Attention DP is enabled, separate draft KV cache is not supported."
            )
            return False

        sparse_cfg = self._sparse_attention_config
        if (sparse_cfg is not None
                and getattr(sparse_cfg, "algorithm", None) == "deepseek_v4"
                and self._mapping.pp_size > 1):
            logger.info(
                "DeepSeek-V4 separate draft KV cache is only supported for PP=1; "
                "folding draft layers into the unified manager for pp_size=%d.",
                self._mapping.pp_size)
            return False
        return should_use_separate_draft_kv_cache(self._speculative_config)

    def _unified_drafter_attention_backend(self) -> Optional[str]:
        """Resolved block-attention backend for DFlash or standalone DSpark."""
        spec_config = self._speculative_config
        if _is_dflash_config(spec_config):
            return spec_config.attention_backend
        if (not _is_dspark_config(spec_config)
                or spec_config.draft_is_embedded_in_target):
            return None
        backend = spec_config.attention_backend
        if backend == "AUTO":
            # The drafter resolves AUTO against its own family and this build.
            draft_model = getattr(self._model_engine.model, "draft_model", None)
            backend = getattr(draft_model, "dflash_attention_backend", None)
        return backend

    def _loaded_standalone_dspark_drafter(
            self) -> Optional["DFlashForCausalLM"]:
        """The loaded standalone DSpark drafter, whose declarations decide how
        it reads its context, or None.

        DFlash keeps its configured backend. Embedded CSA2 DSpark declares its
        layers through ``_get_embedded_draft_layer_specs``.
        """
        spec_config = self._speculative_config
        if (_is_dflash_config(spec_config) or not _is_dspark_config(spec_config)
                or spec_config.draft_is_embedded_in_target):
            return None
        return getattr(self._model_engine.model, "draft_model", None)

    def _unified_drafter_reads_paged_kv(self, backend: Optional[str]) -> bool:
        """Whether the drafter's block attention reads its context KV from the
        manager's pages at this run's page size.

        A loaded DSpark drafter declares it; otherwise only TRTLLM pages of 16,
        32 or 64 tokens.
        """
        drafter = self._loaded_standalone_dspark_drafter()
        if drafter is None:
            return (backend == "TRTLLM"
                    and self._tokens_per_block in (16, 32, 64))
        return drafter.reads_managed_ctx_pages(self._tokens_per_block)

    def _unified_drafter_reads_helix_pages(self) -> bool:
        """Whether the loaded drafter reads a context sharded over helix CP."""
        drafter = self._loaded_standalone_dspark_drafter()
        return drafter is not None and drafter.reads_helix_sharded_ctx_pages

    def _unified_target_manager_cls_supported(self) -> bool:
        """Whether the target's manager class can hold the drafter's layers.

        Managers outside the V2 family predate the appended-draft storage and
        keep the separate-draft-cache fallback; hybrid managers describe
        their own target layers and append the drafter's after them when they
        opt in.
        """
        cls = self._kv_cache_manager_cls
        return (issubclass(cls, KVCacheManagerV2)
                and cls.accepts_appended_draft_layers())

    def _unified_drafter_block_width(self) -> int:
        """Use the loaded checkpoint's slot convention for sizing and allocation."""
        draft_model = getattr(self._model_engine.model, "draft_model", None)
        shift_label = draft_model is not None and draft_model.shift_label
        return get_draft_block_width(self._speculative_config,
                                     shift_label=shift_label)

    def _unified_drafter_name(self) -> str:
        return ("DSpark" if self._speculative_config.spec_dec_mode.is_dspark()
                else "DFlash")

    def _should_unify_dflash_kv_cache(self) -> bool:
        # Cost estimation and allocation must use the same layout, even if
        # the environment or the live pool ratio changes between them.
        return self._unified_draft_kv

    @functools.cached_property
    def _unified_draft_kv(self) -> bool:
        """Whether this run can place target and DFlash or standalone DSpark
        layers in one V2 manager.

        Disaggregated serving shares only when TRTLLM_DISAGG_SHARED_DRAFT_KV
        is "1" or "auto". Unset, it is "auto" for a manager that hosts explicit
        draft layers, whose separate draft pool is not transferred. Such a
        manager's disaggregated workers must all decide alike, so a setting
        each worker sets on its own raises here instead of falling back.
        """
        sharing_requested = False
        if self._is_disagg:
            default = "auto" if self._kv_cache_manager_hosts_draft_layers(
            ) else None
            sharing_requested = os.environ.get("TRTLLM_DISAGG_SHARED_DRAFT_KV",
                                               default) in ("1", "auto")
        blocker, worker_local = self._dflash_unify_blocker_and_scope()
        if blocker is not None:
            if worker_local and sharing_requested:
                raise ValueError(
                    f"{self._unified_drafter_name()}: disaggregated workers "
                    "are configured to share draft KV, but on this "
                    f"worker {blocker}. Change that setting, or set "
                    "TRTLLM_DISAGG_SHARED_DRAFT_KV=0 on every worker to keep "
                    "a separate draft KV cache.")
            if (self._speculative_config is not None
                    and self._unified_drafter_attention_backend() is not None
                    and self._kv_cache_manager_hosts_draft_layers()):
                logger.info_once(
                    f"{self._unified_drafter_name()}: keeping a separate draft "
                    f"KV cache: {blocker}.",
                    key="dflash_hosting_manager_blocker")
            return False
        return not self._is_disagg or sharing_requested

    def _kv_cache_manager_v2_flag(self, attr: str) -> bool:
        """Read a boolean class declaration on the selected V2 KV cache manager class."""
        manager_cls = getattr(self, "_kv_cache_manager_cls", None)
        return (isinstance(manager_cls, type)
                and issubclass(manager_cls, KVCacheManagerV2)
                and getattr(manager_cls, attr))

    def _kv_cache_manager_hosts_draft_layers(self) -> bool:
        """Whether the target's specialized manager accepts explicit draft layer specs."""
        return self._kv_cache_manager_v2_flag("hosts_unified_draft_layers")

    def _kv_cache_manager_describes_target_layers(self) -> bool:
        """Whether the target's manager lays out its target layers itself."""
        return self._kv_cache_manager_v2_flag("describes_own_target_layers")

    def _unified_drafter_reads_page_size(self, tokens_per_block: int) -> bool:
        """Whether the drafter's TRTLLM ops can read the target's pages."""
        draft_model = getattr(self._model_engine.model, "draft_model", None)
        lowerings = getattr(draft_model, "validate_block_attention_windows",
                            None)
        # Every mask a drafter reports lowers to decode; without that report,
        # assume the non-causal context kernel.
        return dflash_trtllm_supports_page_size(
            tokens_per_block,
            has_context_attention=lowerings is None,
            has_folded_decode=lowerings is not None
            and DFLASH_FOLDED_DECODE_LOWERING in lowerings())

    def _check_shared_draft_kv_request(self) -> None:
        """Fail at startup when TRTLLM_DISAGG_SHARED_DRAFT_KV=1 cannot be honored."""
        if (not self._is_disagg
                or os.environ.get("TRTLLM_DISAGG_SHARED_DRAFT_KV") != "1"
                or self._speculative_config is None
                or self._unified_drafter_attention_backend() is None
                or (self._speculative_config.spec_dec_mode.is_dspark()
                    and self._unified_draft_cache_kwargs)):
            return
        blocker = self._dflash_unify_blocker()
        if blocker is not None:
            raise ValueError(
                "TRTLLM_DISAGG_SHARED_DRAFT_KV=1 requires the target and draft "
                f"KV layers to share one KV cache manager, but {blocker}.")

    def _dflash_unify_blocker(self) -> Optional[str]:
        """The reason target and drafter layers cannot share one manager, or None."""
        return self._dflash_unify_blocker_and_scope()[0]

    def _dflash_unify_blocker_and_scope(self) -> tuple[Optional[str], bool]:
        """The unify blocker, and whether a worker-local setting causes it.

        For a manager hosting draft layers, settings every disaggregated worker
        shares (checkpoints, speculative config, attention implementation) are
        checked first; settings each worker sets on its own (parallelism,
        pool_ratio, sequence and window limits, KV compression or mixed
        precision) count only when nothing shared blocks.
        """
        hosts_draft_layers = self._kv_cache_manager_hosts_draft_layers()
        blocker = self._dflash_shared_unify_blocker(
            defer_worker_local=hosts_draft_layers)
        if blocker is not None:
            return blocker, False
        if not hosts_draft_layers:
            # Hybrid managers size their own layer groups. The plain manager
            # builds explicit target and draft specs with the same reuse policy.
            if (self._kv_cache_manager_cls is KVCacheManagerV2
                    and getattr(self, "_pool_ratio_in", None) is not None):
                blocker = self._draft_pool_ratio_blocker(
                    self._unified_target_windows(self._kv_cache_config,
                                                 self._unification_max_seq_len),
                    self._unified_draft_windows())
            return blocker, blocker is not None
        blocker = self._hosting_worker_local_blocker()
        return blocker, blocker is not None

    def _dflash_shared_unify_blocker(self, *,
                                     defer_worker_local: bool) -> Optional[str]:
        """The unify blocker, skipping worker-local settings if deferred."""
        spec_config = self._speculative_config
        if spec_config is None:
            return "speculative decoding is not enabled"
        backend = self._unified_drafter_attention_backend()
        hosts_draft_layers = self._kv_cache_manager_hosts_draft_layers()
        if hosts_draft_layers:
            if backend != "TRTLLM":
                return f"the drafter attention_backend is {backend}, not TRTLLM"
            if not self._unified_drafter_reads_page_size(
                    self._tokens_per_block):
                return (f"the drafter's TRTLLM attention cannot read the "
                        f"target's {self._tokens_per_block}-token pages")
        else:
            if backend is None:
                return "the drafter has no block attention over paged draft KV"
            if not self._unified_drafter_reads_paged_kv(backend):
                return (
                    f"the drafter's {backend} block attention does not read "
                    "paged draft KV from a KV cache manager at "
                    f"tokens_per_block={self._tokens_per_block}")
        if not spec_config._allow_separate_draft_kv_cache:
            return "a separate draft KV cache is not allowed for this configuration"
        if spec_config.draft_len_schedule is not None:
            return "draft_len_schedule is set"
        if self._draft_config is None:
            return "there is no draft model config"
        if not defer_worker_local and self._mapping.pp_size != 1:
            return f"pipeline_parallel_size is {self._mapping.pp_size}, not 1"
        if (not defer_worker_local and self._mapping.cp_size != 1
                and not (self._mapping.has_cp_helix()
                         and self._unified_drafter_reads_helix_pages())):
            return (f"context_parallel_size is {self._mapping.cp_size} and the "
                    "drafter does not read a helix-sharded context")
        if self._llm_args.attn_backend.upper() != "TRTLLM":
            return f"the target attn_backend is {self._llm_args.attn_backend}, not TRTLLM"
        if _has_variable_kv_cache_geometry(
                self._model_engine.model.model_config):
            return "the target uses different KV cache geometry across layers"
        if not defer_worker_local:
            if getattr(self._kv_cache_config, "mixed_precision_kv",
                       None) is not None:
                return "retained-token mixed-precision KV cache is enabled"
            if self._llm_args.kv_cache_compression_config is not None:
                return "KV cache compression is enabled"
        # The target manager must host explicit draft layers or support
        # appending them to its own cache layout.
        if (not hosts_draft_layers
                and not self._unified_target_manager_cls_supported()):
            return (f"the target's {self._kv_cache_manager_cls.__name__} "
                    "cannot hold draft layers")
        target_layout = self._dflash_kv_layout(
            self._model_engine.model.model_config,
            self._model_engine.model.config.torch_dtype)
        draft_model_config = self._get_draft_kv_model_config()
        draft_layout = self._dflash_kv_layout(
            draft_model_config,
            draft_model_config.pretrained_config.torch_dtype)
        if target_layout is None or draft_layout is None:
            logger.info_once(
                f"{self._unified_drafter_name()}: variable per-layer KV "
                "geometry is not supported in a shared "
                "target and draft KV cache; keeping a separate draft KV cache.",
                key="dflash_per_layer_kv_heads_fallback")
            return "the target or drafter has variable per-layer KV geometry"
        # A manager whose appended draft layers inherit the target's kv_factor
        # cannot mix a K-only target with K-and-V draft layers (or vice versa),
        # so keep a separate pool; managers that page each layer through its
        # own factor can share one.
        if (target_layout[3] != draft_layout[3]
                and self._kv_cache_manager_v2_flag(
                    "appended_draft_layers_use_target_kv_factor")):
            reason = ("the target stores a "
                      f"{'K-only' if target_layout[3] else 'K and V'} KV cache "
                      "while the drafter stores a "
                      f"{'K-only' if draft_layout[3] else 'K and V'} one")
            logger.info_once(
                f"{self._unified_drafter_name()}: {reason}; keeping a separate "
                "draft KV cache.",
                key="dflash_k_only_mismatch_fallback")
            return reason
        # The drafter's shared context block table indexes all its layers
        # through one lifecycle; mixed windows need the separate manager.
        if not defer_worker_local and len(set(
                self._unified_draft_windows())) > 1:
            logger.info_once(
                f"{self._unified_drafter_name()}: draft layers have different "
                "effective attention windows; keeping a separate draft KV cache.",
                key="dflash_mixed_draft_windows_fallback")
            return "the draft layers use different attention windows"
        if hosts_draft_layers:
            blocker = self._hosting_manager_blocker(target_layout, draft_layout)
            if blocker is not None:
                return blocker
            target_heads, draft_heads = (getattr(
                config.pretrained_config, "num_key_value_heads",
                None) for config in (self._model_engine.model.model_config,
                                     draft_model_config))
            if self._is_disagg and target_heads != draft_heads:
                # Rank-local head counts can match on one worker's TP layout
                # and not the other's; both workers must make the same choice.
                return (f"the drafter has {draft_heads} KV heads, the target "
                        f"{target_heads}")
        if self._is_disagg and not self._dflash_disagg_layouts_compatible(
                target_layout,
                draft_layout,
                nvfp4_target_with_other_draft=hosts_draft_layers):
            logger.info_once(
                f"{self._unified_drafter_name()}: draft KV layout "
                "(kv_heads, head_dim, dtype, k_only)="
                f"{draft_layout} cannot be transferred with the target's "
                f"{target_layout}; disaggregated serving keeps a separate "
                "draft KV cache.",
                key="dflash_disagg_draft_layout_fallback")
            return (f"the draft KV layout {draft_layout} cannot be transferred "
                    f"with the target's {target_layout} "
                    "(kv_heads, head_dim, dtype, k_only)")
        return None

    def _parallelism_or_kv_format_blocker(self) -> Optional[str]:
        """A blocker from PP, CP, mixed-precision KV or KV compression, or None."""
        if self._mapping.pp_size != 1:
            return f"pipeline_parallel_size is {self._mapping.pp_size}, not 1"
        if self._mapping.cp_size != 1:
            return f"context_parallel_size is {self._mapping.cp_size}, not 1"
        if getattr(self._kv_cache_config, "mixed_precision_kv",
                   None) is not None:
            return "retained-token mixed-precision KV cache is enabled"
        if self._llm_args.kv_cache_compression_config is not None:
            return "KV cache compression is enabled"
        return None

    def _unified_draft_windows(self) -> List[Optional[int]]:
        """The draft layers' resolved attention windows on this rank."""
        draft_model_config = self._get_draft_kv_model_config()
        return _resolve_v2_max_attention_window_vec(
            self._get_draft_max_attention_window(self._unification_max_seq_len,
                                                 self._kv_cache_config),
            self._unification_max_seq_len,
            list(
                self._mapping.pp_layers(
                    int(draft_model_config.pretrained_config.num_hidden_layers))
            ))

    def _hosting_manager_blocker(
            self, target_layout: tuple[int, int, object, bool],
            draft_layout: tuple[int, int, object, bool]) -> Optional[str]:
        """Why a manager hosting draft layer specs would refuse this layout, or None."""
        if draft_layout[2] == tensorrt_llm.bindings.DataType.NVFP4:
            return "the target's KV cache manager does not host NVFP4 draft layers"
        draft_config = self._get_draft_kv_model_config().pretrained_config
        if all(
                get_layer_attention_window(draft_config, layer) is None
                for layer in range(int(draft_config.num_hidden_layers))):
            # Its checkpoint, not a worker setting, decides this, so every
            # worker refuses alike (a worker's max_attention_window is ignored).
            return ("the drafter uses full attention, so its layers would "
                    "share a KV cache lifecycle with target layers")
        head_major = getattr(self._kv_cache_manager_cls,
                             "main_kv_is_head_major", None)
        if (self._is_disagg and head_major is not None and not head_major(
                self._sparse_attention_config, target_layout[2])):
            return ("the target's KV cache manager transfers draft layers "
                    "only with the HND K/V layout")
        return None

    def _unified_target_windows(self, kv_cache_config: KvCacheConfig,
                                max_seq_len: int) -> List[Optional[int]]:
        target = self._model_engine.model.model_config
        windows = kv_cache_config.max_attention_window
        if windows is None:
            if self._kv_cache_manager_cls is KVCacheManagerV2:
                # A single configured pool keeps the target's full-window default,
                # even while estimation clears pool_ratio. A multi-pool ratio
                # sizes the combined specs; checking its arity on the target
                # alone would discard valid SWA groups before adding the drafter.
                ratio = getattr(self, "_pool_ratio_in", None)
                target_ratio = ratio if ratio is not None and len(
                    ratio) == 1 else None
                if getattr(kv_cache_config, "pool_ratio", None) != target_ratio:
                    kv_cache_config = copy.copy(kv_cache_config)
                    kv_cache_config.pool_ratio = target_ratio
            windows = _derive_v2_layer_type_attention_windows(
                kv_cache_config, self._kv_cache_manager_cls, target,
                max_seq_len)
        local_layers = list(
            self._mapping.pp_layers(
                int(target.pretrained_config.num_hidden_layers)))
        return _resolve_v2_max_attention_window_vec(windows, max_seq_len,
                                                    local_layers)

    def _hosting_worker_local_blocker(self) -> Optional[str]:
        """Why a hosting manager would refuse this worker's own settings, or None."""
        blocker = self._parallelism_or_kv_format_blocker()
        if blocker is not None:
            return blocker
        draft_windows = self._unified_draft_windows()
        if len(set(draft_windows)) > 1:
            return "the draft layers use different attention windows"
        target_windows = self._unified_target_windows(
            self._kv_cache_config, self._unification_max_seq_len)
        # Layer specs carry no sinks and share one reuse policy, so equal
        # windows put draft and target layers in one lifecycle.
        if set(draft_windows) & set(target_windows):
            return ("the draft layers would share a KV cache lifecycle with "
                    "target layers")
        return self._draft_pool_ratio_blocker(target_windows, draft_windows)

    def _draft_pool_ratio_blocker(
            self, target_windows: Sequence[Optional[int]],
            draft_windows: Sequence[Optional[int]]) -> Optional[str]:
        # The configured ratio, not the one estimation may clear meanwhile.
        pool_ratio = getattr(self, "_pool_ratio_in", None)
        num_lifecycles = len(set(target_windows).union(draft_windows))
        if pool_ratio is not None and len(pool_ratio) != num_lifecycles:
            return (
                f"kv_cache_config.pool_ratio has {len(pool_ratio)} entries, "
                f"not one per lifecycle ({num_lifecycles}) across target and draft layers"
            )
        return None

    @staticmethod
    def _dflash_disagg_layouts_compatible(
            target_layout: tuple[int, int, object, bool],
            draft_layout: tuple[int, int, object, bool],
            *,
            nvfp4_target_with_other_draft: bool = False) -> bool:
        """Whether the transceiver can move draft layers with the target's.

        Heads are resharded in bytes: a view's bytes per head are its own
        per-layer bytes over the rank's KV-head count, so dtype and head_dim
        may differ. The KV-head count and K-only flag come from the rank's
        single AttentionInfo and must match. NVFP4 adds block-scale views, so
        an NVFP4 side is only paired with an identical layout, unless both are
        K-only (every rank holds the whole latent, so no view is head-sliced)
        or the manager keeps a non-NVFP4 draft in pools of its own
        (``nvfp4_target_with_other_draft``).
        """
        target_heads, _, target_dtype, target_k_only = target_layout
        draft_heads, _, draft_dtype, draft_k_only = draft_layout
        if (target_heads, target_k_only) != (draft_heads, draft_k_only):
            return False
        nvfp4 = tensorrt_llm.bindings.DataType.NVFP4
        return (target_k_only or target_dtype == draft_dtype
                or nvfp4 not in (target_dtype, draft_dtype)
                or (nvfp4_target_with_other_draft and draft_dtype != nvfp4))

    def _dflash_kv_layout(
            self, model_config: ModelConfig,
            fallback_dtype) -> Optional[tuple[int, int, object, bool]]:
        """Rank-local (kv_heads, head_dim, dtype, k_only) of a model's KV layers.

        Returns None when the KV geometry varies per layer.
        """
        config = model_config.pretrained_config
        k_only = is_mla(config)
        model_layer_specs = _get_kv_cache_layer_specs(model_config)
        if k_only:
            heads = 1
            head_dim = config.kv_lora_rank + config.qk_rope_head_dim
        elif model_layer_specs:
            geometries = {(spec.num_kv_heads, spec.head_dim)
                          for spec in model_layer_specs}
            if len(geometries) != 1:
                return None
            heads, head_dim = next(iter(geometries))
        else:
            heads = getattr(config, "num_key_value_heads",
                            config.num_attention_heads)
            if not isinstance(heads, int):
                return None
            head_dim = getattr(config, "head_dim", None)
            if not isinstance(head_dim, int):
                head_dim = config.hidden_size // config.num_attention_heads
        dtype = _kv_cache_dtype(model_config.quant_config, fallback_dtype)
        # Attention DP replicates attention weights, so every rank holds all heads.
        tp_size = config_utils.kv_cache_tp_size(self._mapping)
        return ceil_div(heads, tp_size), head_dim, dtype, k_only

    def _build_unified_dflash_layer_specs(
            self,
            kv_cache_config: KvCacheConfig) -> tuple[KVCacheLayerSpec, ...]:
        """Build the rank-local target+DFlash storage layout used by cost and allocation.

        A target manager that describes its own target layers gets only the
        drafter's.
        """
        if self._standalone_draft_placement() != "appended":
            return ()
        draft_specs = self._build_unified_draft_layer_specs(kv_cache_config)
        if self._kv_cache_manager_describes_target_layers():
            return draft_specs

        target_model_config = self._model_engine.model.model_config
        target_config = target_model_config.pretrained_config
        target_layers = int(target_config.num_hidden_layers)
        target_local_ids = list(self._mapping.pp_layers(target_layers))
        target_heads, target_head_dim, target_dtype, target_k_only = (
            self._dflash_kv_layout(target_model_config,
                                   self._model_engine.model.config.torch_dtype))
        target_windows = self._unified_target_windows(
            kv_cache_config, self._unification_max_seq_len)

        specs = [
            KVCacheLayerSpec(
                global_layer_id=layer_id,
                owner=KVCacheLayerOwner.TARGET,
                dtype=target_dtype,
                num_kv_heads=target_heads,
                head_dim=target_head_dim,
                buffer_roles=kv_cache_buffer_roles(target_dtype,
                                                   k_only=target_k_only),
                sliding_window_size=window,
            ) for layer_id, window in zip(target_local_ids, target_windows)
        ]
        layers = (*specs, *draft_specs)
        if self._kv_cache_manager_v2_flag("requires_unified_layer_specs"):
            layers = self._kv_cache_manager_cls.resolve_unified_layer_specs(
                target_model_config, layers)
        return layers

    def _build_unified_draft_layer_specs(
            self,
            kv_cache_config: KvCacheConfig) -> tuple[KVCacheLayerSpec, ...]:
        """Rank-local storage of the drafter's layers, after the target's."""
        target_layers = int(self._model_engine.model.model_config.
                            pretrained_config.num_hidden_layers)
        draft_model_config = self._get_draft_kv_model_config()
        draft_config = draft_model_config.pretrained_config
        draft_layers = int(draft_config.num_hidden_layers)
        draft_local_ids = list(self._mapping.pp_layers(draft_layers))
        draft_heads, draft_head_dim, draft_dtype, draft_k_only = (
            self._dflash_kv_layout(draft_model_config,
                                   draft_config.torch_dtype))
        draft_windows = _resolve_v2_max_attention_window_vec(
            self._get_draft_max_attention_window(self._unification_max_seq_len,
                                                 kv_cache_config),
            self._unification_max_seq_len,
            draft_local_ids,
        )
        return tuple(
            KVCacheLayerSpec(
                global_layer_id=target_layers + layer_id,
                owner=KVCacheLayerOwner.DRAFT,
                dtype=draft_dtype,
                num_kv_heads=draft_heads,
                head_dim=draft_head_dim,
                buffer_roles=kv_cache_buffer_roles(draft_dtype,
                                                   k_only=draft_k_only),
                sliding_window_size=window,
            ) for layer_id, window in zip(draft_local_ids, draft_windows))

    @functools.cached_property
    def _unified_draft_cache_kwargs(self) -> dict:
        """``draft_*`` constructor arguments of a unified draft cache; empty without one.

        A manager class that stores a standalone drafter's context KV as extra
        layers of the target manager declares them for this deployment with the
        classmethod ``unified_draft_cache_kwargs``, which also rejects the
        drafter settings it cannot serve.
        """
        manager_cls = getattr(self, "_kv_cache_manager_cls", None)
        if not isinstance(manager_cls, type):
            return {}
        declare = getattr(manager_cls, "unified_draft_cache_kwargs", None)
        if declare is None:
            return {}
        return dict(
            declare(model_engine=self._model_engine,
                    draft_config=self._draft_config,
                    spec_config=self._speculative_config,
                    mapping=self._mapping,
                    kv_cache_config=self._kv_cache_config,
                    is_disagg=self._is_disagg))

    def _joint_reuse_supported(self) -> bool:
        """Span half of the pairing decision; ``build_managers`` ANDs it with
        ``has_separate_one_model_draft``. ``False`` = leave the run unpaired.
        """
        if not self._is_kv_cache_manager_v2:
            return False
        lookahead = draft_prompt_lookahead(self._speculative_config)
        if lookahead is None:
            return False
        if lookahead > 0 and not getattr(self._kv_cache_manager_cls,
                                         "_supports_draft_reuse_match_backoff",
                                         False):
            # The opt-out is about backing the match off by `lookahead` tokens,
            # which a specialized commit/history protocol (recurrent snapshots,
            # DSA) cannot express. A zero span asks for no backoff at all, so
            # every backoff-sized path stays a no-op and the pairing is safe.
            # The pool that has to express the backoff is the draft pool, which
            # holds only the speculation layers.
            return False
        return True

    def _get_draft_mapping(self) -> Mapping:
        """Mapping the drafter's KV is sized and allocated with.

        Under helix the drafter is dense, built against the repurposed mapping
        (CP ranks become TP ranks), so its paged manager needs the CP-free
        mapping: the round-robin ledger applies to the TARGET KV alone, and
        KVCacheManagerV2 rejects is_draft x helix outright.

        Heads are sharded like the drafter's attention: helix + attention DP
        builds it head-TP (``mapping_for_full_rows``), unlike the executor mapping.
        """
        mapping = (self._draft_config.mapping
                   if self._draft_config is not None else self._mapping)
        return (mapping.repurpose_helix_cp_to_tp()
                if mapping.has_cp_helix() else mapping)

    def _get_effective_draft_config(self) -> ModelConfig:
        """
        Return the ModelConfig to use for draft KV cache creation.

        For Eagle3 and draft-target one-model modes, a dedicated draft config
        is provided at construction time.  For MTP one-model mode, no separate
        draft config exists because the MTP layers share the same architecture
        as the target model.  In that case we fall back to the target model's
        config so that the draft KV cache is created with the correct layout.
        """
        if self._draft_config is not None:
            return self._draft_config
        # MTP: MTP layers reuse the target model architecture, so the target
        # model's config describes the correct KV cache layout for the draft
        # layers as well.
        return self._model_engine.model.model_config

    def _get_draft_kv_model_config(self) -> ModelConfig:
        """The draft ModelConfig describing the KV pool as it is ALLOCATED.

        The args-level ``kv_cache_config.dtype`` sync stamps the TARGET's fp8 or
        nvfp4 KV algo onto every loaded model, including a standalone drafter. The drafter
        stores and reads its pool in its weights dtype (DFlash validates a bf16 pool
        and otherwise falls back to the max_seq_len-dense private arena, which OOMs at
        long context), so the pool dtype must follow the drafter.

        Every consumer of draft KV bytes must go through here. If the budget split
        and the allocation read different dtypes, the split charges fp8 bytes for a
        bf16 pool and the draft manager gets HALF the target's tokens. The capacity
        scheduler admits on the target pool alone, so past ~50% target utilization it
        raises "Draft KV cache context resize failed", fatal to every rank.
        """
        effective_draft_config = self._get_effective_draft_config()
        # Narrower than is_external_drafter(), matching
        # _should_create_separate_draft_kv_cache. PARD and DRAFT_TARGET_ONE_MODEL
        # reach here too and can carry a genuine fp8 KV algo of their own, which
        # dtype="auto" keeps; dropping it would allocate bf16 under attention
        # modules that still read and write fp8.
        spec_dec_mode = self._speculative_config.spec_dec_mode
        if not (spec_dec_mode.is_dflash() or spec_dec_mode.is_dspark()):
            return effective_draft_config
        declared_dtype = self._declared_draft_kv_dtype()
        if declared_dtype == torch.float8_e4m3fn:
            logger.info_once(
                "External drafter declares an FP8 E4M3 KV pool "
                "(draft_kv_dtype); the draft layers are allocated in FP8.",
                key="draft_kv_dtype_fp8")
            return self._get_kv_quantized_model_config(effective_draft_config,
                                                       QuantAlgo.FP8)
        if declared_dtype is not None and declared_dtype not in (
                torch.float16, torch.bfloat16):
            raise ValueError(
                f"Unsupported draft_kv_dtype {declared_dtype} declared by the "
                "drafter; expected torch.float8_e4m3fn, torch.bfloat16 or "
                "torch.float16.")
        weights_dtype = getattr(
            getattr(effective_draft_config, "pretrained_config", None),
            "torch_dtype", None)
        if (declared_dtype is not None
                and isinstance(weights_dtype, torch.dtype)
                and declared_dtype != weights_dtype):
            # An unquantized draft pool is stored in the drafter's weights dtype.
            raise ValueError(
                f"The drafter declares draft_kv_dtype {declared_dtype}, but its "
                f"unquantized KV pool is stored in its weights dtype "
                f"{weights_dtype}.")
        quant_config = getattr(effective_draft_config, "quant_config", None)
        if quant_config is None or not quant_config.quant_mode.has_kv_cache_quant(
        ):
            return effective_draft_config
        logger.info(
            "External drafter KV pool keeps the drafter dtype; dropping "
            "the KV quantization inherited from the target.")
        return self._get_unquantized_kv_model_config(effective_draft_config)

    def _get_context_kv_only_drafter_reserve(self, fraction: float) -> int:
        """KV budget that keeps a context-KV-only drafter out of PyTorch's headroom.

        A drafter that declares ``context_kv_only`` (it only computes the
        prompt's draft KV, on a context server) is a resident cost of that
        server. Its weights, derived tables and capture buffers are allocated
        by the profiling forward, so they are in the measured peak, and
        ``fraction`` of the memory left after the peak goes to the KV cache.
        Each resident byte therefore costs the KV cache only ``fraction`` of a
        byte and the PyTorch cap (set from what the KV cache leaves) the rest,
        so the headroom above the resident tensors shrinks by ``1 - fraction``
        of the drafter. A context server's activation peak is not what the
        profile measured (attention over long reused prefixes), and that
        headroom is what absorbs it, so the remainder comes out of the KV
        budget as well: the drafter then costs the headroom nothing.

        Returns:
            ``(1 - fraction)`` times the bytes of the CUDA tensors held by the
            draft model (minus storage shared with the target) and the
            speculative metadata; 0 unless the drafter declares
            ``context_kv_only``.
        """
        model = self._model_engine.model
        draft_model = getattr(model, "draft_model", None)
        if getattr(draft_model, "context_kv_only", False) is not True:
            return 0
        tensors = [*draft_model.parameters(), *draft_model.buffers()]
        for module in draft_model.modules():
            tensors.extend(_cuda_tensor_attributes(module))
        spec_metadata = getattr(self._model_engine, "spec_metadata", None)
        if spec_metadata is not None:
            tensors.extend(_cuda_tensor_attributes(spec_metadata))
        # Storage the target also holds (tied embeddings, say) is the
        # target's cost. The drafter's own tensors are those under the paths
        # it is registered at inside the model.
        draft_prefixes = tuple(
            f"{name}."
            for name, module in model.named_modules(remove_duplicate=False)
            if module is draft_model)
        shared = {
            tensor.untyped_storage().data_ptr()
            for name, tensor in (
                *model.named_parameters(remove_duplicate=False),
                *model.named_buffers(remove_duplicate=False),
            ) if tensor.is_cuda and not name.startswith(draft_prefixes)
        }
        resident = _unique_cuda_storage_bytes(tensors, exclude=shared)
        logger.info(
            f"Context-KV-only drafter: {resident / GB:.2f} GiB of resident CUDA tensors."
        )
        return int((1.0 - fraction) * resident)

    def _declared_draft_kv_dtype(self) -> Optional[torch.dtype]:
        """KV pool dtype the loaded drafter declares (``draft_kv_dtype``), or None.

        A drafter without the declaration stores its pool in its weights
        dtype. The declaration belongs to the drafter class, so the context
        and generation servers of one model agree on it.
        """
        draft_model = getattr(self._model_engine.model, "draft_model", None)
        declared = getattr(draft_model, "draft_kv_dtype", None)
        if declared is not None and not isinstance(declared, torch.dtype):
            raise ValueError(
                f"The drafter's draft_kv_dtype must be a torch.dtype, got "
                f"{declared!r}.")
        return declared

    @staticmethod
    def _get_kv_quantized_model_config(model_config: ModelConfig,
                                       kv_cache_quant_algo) -> ModelConfig:
        """Describe a KV pool in ``kv_cache_quant_algo`` without changing the model config."""
        quant_config = model_config.quant_config
        if (quant_config is not None
                and quant_config.kv_cache_quant_algo == kv_cache_quant_algo):
            return model_config
        quant = (copy.copy(quant_config)
                 if quant_config is not None else QuantConfig())
        quant.kv_cache_quant_algo = kv_cache_quant_algo
        # Drop the cached properties the copy carries, see
        # _get_unquantized_kv_model_config.
        quant.__dict__.pop("quant_mode", None)
        quant.__dict__.pop("layer_quant_mode", None)
        model_config = copy.copy(model_config)
        model_config.quant_config = quant
        return model_config

    @staticmethod
    def _get_unquantized_kv_model_config(
            model_config: ModelConfig) -> ModelConfig:
        """Describe a model-dtype KV pool without changing the model config."""
        quant_config = model_config.quant_config
        if quant_config is None or quant_config.kv_cache_quant_algo is None:
            return model_config
        neutral_quant = copy.copy(quant_config)
        neutral_quant.kv_cache_quant_algo = None
        # QuantConfig.quant_mode and .layer_quant_mode are both cached_property
        # and the copy carries the already-computed caches, so BOTH must be
        # dropped for the mutation to take: _create_kv_cache_manager reads
        # quant_mode off this copy, and layer_quant_mode is the pair's other
        # half, stale in the same way.
        neutral_quant.__dict__.pop("quant_mode", None)
        neutral_quant.__dict__.pop("layer_quant_mode", None)
        # No _frozen dance: ModelConfig.__setattr__ exempts quant_config by
        # name, and restoring _frozen to True would freeze a copy whose source
        # may not have been frozen.
        model_config = copy.copy(model_config)
        model_config.quant_config = neutral_quant
        return model_config

    def _get_draft_tokens_per_block(self) -> int:
        """Page size of the separate one-model draft KV pool.

        A standalone drafter (DFlash, standalone DSpark) keeps
        self._tokens_per_block when every drafter block-decode kernel accepts
        it (``_DRAFTER_KERNEL_TOKENS_PER_BLOCK``), and otherwise gets its own
        page size, ``_STANDALONE_DRAFT_TOKENS_PER_BLOCK``: the target's value
        can be one the drafter's kernels reject (FP4 MLA forces 128;
        trtllm-gen MLA decode takes only 32 or 64). Those drafters read their
        pool geometry from the manager, so nothing else has to agree.

        Every other separate draft pool (MTP, Eagle3, ...) keeps the target's
        page size: its draft layers run through the target's attention
        metadata, which is not re-planned for a different page size.

        Both the budget split (_get_draft_cache_cost) and the allocation
        (_create_one_model_draft_kv_cache_manager) must go through here, or
        the split charges one page granularity and the pool uses another.
        """
        spec_dec_mode = self._speculative_config.spec_dec_mode
        if ((spec_dec_mode.is_dflash() or spec_dec_mode.is_dspark()) and
                self._tokens_per_block not in _DRAFTER_KERNEL_TOKENS_PER_BLOCK):
            return _STANDALONE_DRAFT_TOKENS_PER_BLOCK
        return self._tokens_per_block

    def _get_num_draft_layers(self) -> int:
        """Return the actual number of draft KV cache layers.

        This must stay in sync with the num_layers passed to the draft KV
        cache manager constructor in _create_one_model_draft_kv_cache_manager.
        """
        if self._speculative_config.spec_dec_mode.is_external_drafter():
            return self._draft_config.pretrained_config.num_hidden_layers
        return get_num_spec_layers(self._speculative_config)

    def _get_draft_max_attention_window(
        self,
        max_seq_len: int,
        kv_cache_config: KvCacheConfig,
    ) -> Optional[List[int]]:
        """Derive the draft manager's per-layer attention windows."""
        effective_draft_config = self._get_effective_draft_config()
        return _derive_draft_max_attention_window(
            kv_cache_config,
            effective_draft_config.pretrained_config,
            max_seq_len,
            self._get_num_draft_layers(),
        )

    def _is_standalone_draft_pool(self) -> bool:
        """Whether the separate draft pool is funded as a standalone drafter's.

        True for the DFlash/DSpark drafter whose model opts into the draft
        pool fixes (``RuntimeHooks.draft_pool_fixes``). Its pool mirrors the
        target per request (``KVCacheManagerV2._prepare_draft_resources``) and
        is never shared between requests: block reuse lets the target hold a
        prompt prefix once for every request that matches it, while each mirror
        stores the drafter's K/V for that prefix privately. The target's
        per-token funding therefore does not bound the mirrors, and the pool is
        funded as a fixed cost for the mirrors that can be resident at once
        (``_standalone_draft_pool_cost``). The opt-in matters because only with
        it does a mirror release its stale window pages before a context chunk
        is allocated (``_resize_draft_context``), which the windowed funding
        relies on.
        """
        spec_dec_mode = self._speculative_config.spec_dec_mode
        if not (spec_dec_mode.is_dflash() or spec_dec_mode.is_dspark()):
            return False
        return self._draft_kv_opt_ins.get("draft_pool_fixes", False)

    def _standalone_draft_mirror_window(self, kv_cache_config: KvCacheConfig,
                                        tokens_per_block: int) -> Optional[int]:
        """The largest attention window the standalone drafter's pool keeps,
        as the manager will hold it, or None when a layer attends to the whole
        context.

        The manager extends sliding windows by the reuse-match backoff under
        block reuse, then by the draft slot trail of a windowed DFlash/DSpark
        drafter (``KVCacheManagerV2.__init__``), so the funded window does the
        same at the draft pool's ``tokens_per_block``.
        """
        from .kv_cache import kv_cache_manager_v2 as kvcm
        windows = self._get_draft_max_attention_window(self._max_seq_len,
                                                       kv_cache_config)
        if windows is None:
            return None
        if kv_cache_config.enable_block_reuse:
            windows = kvcm._extend_swa_windows_for_reuse(
                windows,
                draft_prompt_lookahead(self._speculative_config) or 0,
                self._max_seq_len)
        windows = kvcm._extend_swa_windows_for_reuse(
            windows,
            kvcm._draft_slot_trail_tokens(self._speculative_config,
                                          is_draft=True,
                                          tokens_per_block=tokens_per_block),
            self._max_seq_len)
        if any(window is None or window >= self._max_seq_len
               for window in windows):
            return None
        return max(windows)

    def _standalone_draft_per_token_cost(self, manager_cls, model_config,
                                         draft_kv_cache_config: KvCacheConfig,
                                         mapping,
                                         tokens_per_block: int) -> CacheCost:
        """The standalone drafter's KV bytes per token, as a pure slope.

        Costed with its windows, the drafter's pool is a window-sized fixed
        cost with no per-token slope (``get_cache_size_per_token`` charges a
        sliding-window layer per request, not per token), which is not what
        ``_standalone_draft_pool_cost`` multiplies by. The same layers costed
        without windows give the bytes one token of drafter K/V occupies, on
        the same manager class and dtype path the pool is allocated with.
        The allocator's one-request quota floor rides along for the
        full-context pool, which is funded with this cost as is.
        """
        cost = self._per_manager_cache_cost(
            manager_cls,
            model_config,
            draft_kv_cache_config.model_copy(
                update={"max_attention_window": None}),
            mapping=mapping,
            tokens_per_block=tokens_per_block,
            is_draft=True,
            include_request_cost=True)
        return dataclasses.replace(cost, bytes_per_request=None)

    def _standalone_draft_pool_cost(self, per_token_cost: CacheCost,
                                    kv_cache_config: KvCacheConfig,
                                    tokens_per_block: int) -> CacheCost:
        """Funding for the standalone drafter's pool.

        ``per_token_cost`` is the drafter's KV cost per token
        (``_standalone_draft_per_token_cost``): a slope and no fixed part.

        The pool carries the drafter's attention windows, so a mirror's live
        pages are bounded by what its window keeps plus what it is computing:
        the manager releases pages below ``history + 1 - window`` on every
        resize (``AttnLifeCycle::getStaleRange``), and the mirror carries the
        chunk start as its history on each context resize and the generated
        length on each generation update. The chunk is at most
        ``max_num_tokens``; the generation headroom is counted twice because
        the first generation step grows the mirror by another step before
        ``update_resources`` advances its history; one page covers the live
        interval straddling page boundaries at both ends. The number of such
        mirrors is the number of requests that can hold KV at once
        (``KVCacheManagerV2.max_admissible_sequences``, see
        ``_compute_index_mapper_capacity``). The same bound holds with or
        without block reuse.

        Without a window a mirror keeps its whole context. Then the target's
        per-token funding bounds the mirrors as long as the target holds every
        token itself, and under block reuse the pool is funded for that many
        full-length mirrors instead.
        """
        from .kv_cache.kv_cache_manager_v2 import (
            _compute_index_mapper_capacity, _get_generation_kv_capacity)
        if per_token_cost.slope <= 0 or per_token_cost.intercept != 0:
            # A windowed cost (slope 0, fixed part) would fund the pool with
            # zero bytes and the executor would fail to create the KV cache.
            raise ValueError(
                "Standalone draft pool funding needs the drafter's bytes per "
                f"token as a pure slope, got {per_token_cost}.")
        _, headroom = _get_generation_kv_capacity(
            self._speculative_config,
            is_draft=True,
            draft_kv_reserve_guard=self._draft_kv_opt_ins.get(
                "draft_kv_reserve_guard", False))
        num_mirrors, _ = _compute_index_mapper_capacity(
            self._max_batch_size,
            self._mapping,
            is_disagg=self._is_disagg,
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            num_reserved_index_slots=0,
            has_guard_page=False,
            gen_preemption_headroom=self._gen_preemption_headroom,
            prefetch_headroom=disagg_gen_prefetch_leases(
                is_disagg=self._is_disagg, mapping=self._mapping))
        window = self._standalone_draft_mirror_window(kv_cache_config,
                                                      tokens_per_block)
        if window is None:
            if not kv_cache_config.enable_block_reuse:
                return per_token_cost
            tokens_per_mirror = self._max_seq_len + headroom
        else:
            tokens_per_mirror = (window + self._max_num_tokens + 2 * headroom +
                                 tokens_per_block)
        return self._standalone_draft_pool_worst_case_cost(
            per_token_cost.slope, tokens_per_block, tokens_per_mirror,
            num_mirrors, kv_cache_config.max_util_for_resume)

    @staticmethod
    def _standalone_draft_pool_worst_case_cost(
            bytes_per_token: int, tokens_per_block: int,
            tokens_per_request: int, num_mirrors: int,
            max_util_for_resume: float) -> CacheCost:
        """``num_mirrors`` mirrors of ``tokens_per_request`` tokens, page
        rounded per request and scaled to the resume watermark like the
        manager's fixed costs (``KVCacheManagerV2.get_cache_size_per_token``)."""
        pages = num_mirrors * math.ceil(tokens_per_request / tokens_per_block)
        resume_util = float(np.float32(max_util_for_resume))
        return CacheCost(slope=0,
                         intercept=math.ceil(pages / resume_util) *
                         tokens_per_block * bytes_per_token)

    def _get_one_model_draft_kv_cache_config(
        self,
        kv_cache_config: KvCacheConfig,
        max_seq_len: int,
        *,
        estimating_kv_cache: bool = False,
    ) -> KvCacheConfig:
        """Return a clone with the draft manager's attention-window layout."""
        # Estimation uses a small max_tokens-sized temporary draft cache before
        # the measured GPU budget is available to split. Applying VSWA there
        # would size every window pool from the unsplit free-memory budget. A
        # single window keeps one pool, and the draft is charged a window per
        # request, as at runtime, rather than every token.
        max_attention_window = self._get_draft_max_attention_window(
            max_seq_len, kv_cache_config)
        if estimating_kv_cache and uses_vswa_kv_cache_layout(
                max_attention_window):
            max_attention_window = None
        # Scratch pages belong to target prefill; the private draft manager
        # needs persistent pages for its managed context.
        update = {
            "max_attention_window": max_attention_window,
            "enable_swa_scratch_reuse": False
        }
        if (kv_cache_config.mixed_precision_kv is not None and
                not self._speculative_config.spec_dec_mode.is_mtp_one_model()):
            # MTP layers use mixed-precision KV like the target; a drafter with
            # its own architecture uses the "auto" KV dtype instead.
            update["dtype"] = "auto"
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            # The separate drafter has its own architecture and cache format.
            update["mamba_state_config"] = (
                kv_cache_config.mamba_state_config.model_copy(
                    update={"kda_2fp4_replay": False}))
        return kv_cache_config.model_copy(update=update)

    def _create_one_model_draft_kv_cache_manager(
        self,
        max_seq_len: int,
        estimating_kv_cache: bool = False,
        kv_cache_config_override: Optional[KvCacheConfig] = None,
        cold_page_codec_provider: Optional[object] = None,
        remote_donor: Optional["RemoteMemDonor"] = None,
    ) -> Optional[KVCacheManager]:
        """
        Create a KV cache manager for draft model layers in one-model mode
        when target and draft have different KV cache layouts. `remote_donor`
        is the target's donation, which the draft waits for but does not own.
        """
        num_draft_layers = self._get_num_draft_layers()
        spec_dec_layer_mask = self._get_one_model_draft_layer_mask()

        # Get the effective draft config (explicit draft_config if available,
        # otherwise fall back to target model config for MTP), with the
        # target's inherited fp8/nvfp4 KV algo dropped for a standalone drafter. The
        # budget split in _get_kv_size_per_token resolves it through the SAME
        # helper, so the bytes/token it charges match the pool allocated here.
        effective_draft_config = self._get_draft_kv_model_config()

        kv_cache_config = (kv_cache_config_override if kv_cache_config_override
                           is not None else self._kv_cache_config)
        draft_kv_config = self._get_one_model_draft_kv_cache_config(
            kv_cache_config,
            max_seq_len,
            estimating_kv_cache=estimating_kv_cache)
        draft_kv_config.max_attention_window = (
            _expand_attention_window_pattern_to_global_layers(
                draft_kv_config.max_attention_window,
                spec_dec_layer_mask,
            ))
        # An MTP draft manager under the cold-page window has high layers too.
        cold_page_window = getattr(cold_page_codec_provider,
                                   "mixed_precision_high_window", None)
        draft_has_high_layers = (
            self._speculative_config.spec_dec_mode.is_mtp_one_model()
            and cold_page_window is not None)
        _fit_draft_pool_ratio(
            draft_kv_config,
            has_mixed_precision_high_layers=draft_has_high_layers)
        if uses_vswa_kv_cache_layout(draft_kv_config.max_attention_window):
            logger.info(
                f"Derived draft KV cache max_attention_window for separate "
                f"draft manager: {draft_kv_config.max_attention_window}")
        # Get the appropriate KV cache manager class for the draft model (the
        # target model's RuntimeHooks.kv_cache_manager_cls does not apply).
        draft_kv_cache_manager_cls = get_kv_cache_manager_cls(
            effective_draft_config,
            draft_kv_config,
            is_disagg=self._is_disagg,
            cache_transceiver_config=self._cache_transceiver_config)
        draft_kv_cache_manager_cls = self._validate_or_fallback_kv_cache_manager_v2(
            draft_kv_cache_manager_cls, effective_draft_config, draft_kv_config)

        estimating_kv_cache = estimating_kv_cache and not self._skip_est
        # For MTP with models using sparse attention (e.g., DeepSeek V3 with DSA),
        # the draft layers share the same architecture as the target model and need
        # the sparse_attention_config. Get it from effective_draft_config which
        # falls back to the target model's config for MTP mode.
        sparse_attn_config = effective_draft_config.sparse_attention_config
        draft_mapping = self._get_draft_mapping()
        draft_tokens_per_block = self._get_draft_tokens_per_block()
        if draft_tokens_per_block != self._tokens_per_block:
            # Logged because nothing fails when the two differ: only the draft
            # pool's block count, block-table width and fragmentation change.
            logger.info(
                f"Separate draft KV cache page size {draft_tokens_per_block} "
                f"(target pool uses {self._tokens_per_block}).")
        draft_kv_cache_manager = _create_kv_cache_manager(
            model_engine=None,
            numa_local_pinned_buffers=runtime_hooks_of(
                self._model_engine.model).numa_local_pinned_buffers,
            max_cuda_graph_batch_size=self._model_engine.
            max_cuda_graph_batch_size,
            kv_cache_manager_cls=draft_kv_cache_manager_cls,
            mapping=draft_mapping,
            kv_cache_config=draft_kv_config,
            tokens_per_block=draft_tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=self._max_batch_size,
            gen_preemption_headroom=self._gen_preemption_headroom,
            spec_config=self._speculative_config,
            sparse_attention_config=sparse_attn_config,
            max_num_tokens=self._max_num_tokens,
            max_beam_width=self._max_beam_width,
            kv_connector_manager=self._kv_connector_manager,
            estimating_kv_cache=estimating_kv_cache,
            enable_kv_cache_stats=self._enable_kv_cache_stats()
            and not estimating_kv_cache,
            execution_stream=self._execution_stream,
            # One-model draft specific overrides
            model_config=effective_draft_config,
            dtype=effective_draft_config.pretrained_config.torch_dtype,
            is_draft=True,
            layer_mask=spec_dec_layer_mask,
            num_layers=num_draft_layers,
            is_disagg=self._is_disagg,
            enable_locality_domains=getattr(self._llm_args,
                                            "enable_locality_domains", False),
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            cold_page_codec_provider=cold_page_codec_provider,
            joint_kv_cache_reuse=self._joint_kv_cache_reuse,
            remote_donor=remote_donor,
            **self._draft_kv_opt_ins,
        )
        _arm_kv_cache_fast_paths(draft_kv_cache_manager,
                                 self._model_engine.model)
        return draft_kv_cache_manager

    def _get_target_and_draft_cache_costs(
        self,
        kv_cache_config: Optional[KvCacheConfig] = None,
        *,
        include_request_cost: bool = False,
    ) -> Optional[tuple[CacheCost, CacheCost]]:
        """Per-manager KV cache costs for target and draft layers.

        ``include_request_cost`` additionally attaches the optional per-request
        estimates (``CacheCost.bytes_per_request`` and
        ``CacheCost.quota_per_request``) to each cost. Only the GPU budget
        split uses them; default callers keep the plain affine costs.
        """
        target_kv_cache_config = (kv_cache_config if kv_cache_config is not None
                                  else self._kv_cache_config)
        use_separate_draft_kv_cache = (
            self._should_create_separate_draft_kv_cache())
        target_kv = self._per_manager_cache_cost(
            self._kv_cache_manager_cls,
            self._model_engine.model.model_config,
            target_kv_cache_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            include_request_cost=include_request_cost)
        # Estimate the draft component directly so its independently modelled
        # affine intercept is preserved exactly.
        draft_kv = self._get_draft_cache_cost(
            target_kv_cache_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            include_request_cost=include_request_cost,
        )
        if draft_kv is None:
            return None
        costs = (target_kv, draft_kv)
        if any(cost.slope < 0 or cost.intercept < 0 or (
                cost.slope == 0 and cost.intercept == 0) for cost in costs):
            return None
        return target_kv, draft_kv

    def _compute_draft_budget_shares(
        self,
        total_budget: int,
        target_kv: CacheCost,
        draft_kv: CacheCost,
    ) -> Optional[tuple[int, int]]:
        """Split *total_budget* into (target_budget, draft_budget) byte shares.

        Both managers' affine intercepts are reserved first; the remaining
        (slope) budget is weighed by slope-funded per-request spend
        (``CacheCost.bytes_per_request``, which excludes the retention the
        intercept already pays) when both managers report it, and by per-token
        cost otherwise. The per-token weighting hands both pools the same token
        capacity, which under-budgets the draft pool whenever the target bounds
        retention with windows the intercept does not carry while every draft
        mirror is reserved at the request's full context length: the draft pool
        then caps concurrency while the target pool sits mostly idle. Weighting
        by the uncovered per-request spend sizes both pools for the same
        worst-case request count instead.

        Under per-request weighting the draft share is additionally capped at
        ``max_batch_size`` full-length mirrors — the pool can never hold more
        than the scheduler admits, so any excess share stays with the target —
        using the per-mirror allocator quota (``CacheCost.quota_per_request``:
        resume-utilization headroom and allocation granularity included) when
        the manager reports it. That quota also floors the draft share: the
        allocator raises any smaller quota at construction regardless of the
        split, so assigning less would silently overcommit the target's share.
        A floor that does not fit in the budget remaining after both
        intercepts makes the split infeasible (``None``), like an unfundable
        fixed cost; flooring anyway would push the target below its intercept.
        """
        intercept_total = target_kv.intercept + draft_kv.intercept
        slope_budget = total_budget - intercept_total
        slope_total = target_kv.slope + draft_kv.slope
        if slope_budget < 0:
            logger.warning(
                f"KV cache budget {total_budget} is smaller than the fixed "
                f"cache cost {intercept_total}; cannot split between "
                f"target and draft.")
            return None
        if slope_budget == 0 and slope_total > 0:
            logger.warning(
                f"KV cache budget {total_budget} leaves no capacity beyond "
                f"the fixed cache cost {intercept_total}; cannot split "
                f"between target and draft with a per-token cache cost.")
            return None
        per_request_weighted = (target_kv.bytes_per_request is not None
                                and draft_kv.bytes_per_request is not None
                                and target_kv.bytes_per_request +
                                draft_kv.bytes_per_request > 0)
        if per_request_weighted:
            target_weight = target_kv.bytes_per_request
            draft_weight = draft_kv.bytes_per_request
        else:
            target_weight = target_kv.slope
            draft_weight = draft_kv.slope
        weight_total = target_weight + draft_weight
        draft_slope_share = (slope_budget * draft_weight //
                             weight_total if weight_total > 0 else 0)
        if per_request_weighted and self._max_batch_size > 0:
            # Cap in allocator-quota units when known: the usable-bytes
            # estimate under-reserves by the resume-utilization headroom and
            # the allocation granularity the runtime rounds each pool to.
            draft_bytes_per_mirror = (draft_kv.quota_per_request
                                      if draft_kv.quota_per_request is not None
                                      else draft_kv.bytes_per_request)
            # A disaggregated generation worker that prefetches KV holds that
            # many more mirrors at once (disagg_gen_prefetch; 0 by default).
            num_mirrors = self._max_batch_size + disagg_gen_prefetch_leases(
                is_disagg=self._is_disagg, mapping=self._mapping)
            max_useful_draft_bytes = num_mirrors * draft_bytes_per_mirror
            draft_slope_share = min(draft_slope_share, max_useful_draft_bytes)
        if draft_kv.quota_per_request is not None:
            if draft_kv.quota_per_request > slope_budget:
                # The allocator will raise the draft quota to this one-request
                # floor at construction regardless of the split, so a budget
                # that cannot fund it alongside both intercepts is infeasible,
                # exactly like an unfundable fixed cost. Flooring anyway would
                # silently push the target below its intercept.
                logger.warning(
                    f"KV cache budget {total_budget} cannot fund the draft "
                    f"manager's minimum allocator quota "
                    f"({draft_kv.quota_per_request} bytes for one max-length "
                    f"request) beyond the fixed cache cost {intercept_total}; "
                    f"cannot split between target and draft.")
                return None
            # The allocator raises any smaller quota to this one-request floor
            # at construction regardless of the split, so assigning less would
            # silently overcommit the target's share.
            draft_slope_share = max(draft_slope_share,
                                    draft_kv.quota_per_request)
        draft_budget = draft_kv.intercept + draft_slope_share
        target_budget = total_budget - draft_budget
        return target_budget, draft_budget

    def _bound_unsplit_v2_draft_by_tokens(
        self,
        total_budget: int,
        target_kv_cache_config: KvCacheConfig,
        draft_kv_cache_config: Optional[KvCacheConfig],
    ) -> Optional[KvCacheConfig]:
        """Backstop for a one-model V2 draft whose GPU budget cannot be split.

        When the per-manager costs are unavailable the split returns the
        configs unchanged, so the draft would read the target's whole
        max_gpu_total_bytes and claim the budget a second time. Bound the draft
        alone by the token capacity of that budget instead: its V2 quota
        becomes min(max_gpu_total_bytes, max_tokens * draft bytes/token), as V1
        does with a shared max_tokens. The target config is never touched, so a
        successful split (which already sizes both managers) is unaffected.
        """
        if (not self._is_kv_cache_manager_v2
                or not self._should_create_separate_draft_kv_cache()
                or target_kv_cache_config.max_tokens is not None):
            return draft_kv_cache_config
        max_tokens = self._get_kv_size_per_token(
            target_kv_cache_config).tokens_for_budget(total_budget)
        # When every attention layer is windowed the per-token slope is 0 and
        # tokens_for_budget returns 0. V2 treats an unset max_tokens as
        # unbounded, so leave it unset rather than impose a cap of zero.
        if max_tokens <= 0:
            return draft_kv_cache_config
        bounded = (draft_kv_cache_config if draft_kv_cache_config is not None
                   else target_kv_cache_config).model_copy()
        bounded.max_tokens = max_tokens
        logger.info(
            f"Cannot split KV cache max_gpu_total_bytes between target and "
            f"draft; bounding the draft to max_tokens={max_tokens}.")
        return bounded

    # Warn only when admissible concurrency exceeds the graph-covered range
    # by this factor, so a small overshoot off-graph does not trip it.
    _CUDA_GRAPH_CAPTURE_WARN_FACTOR = 1.5

    def _warn_if_admitted_concurrency_outruns_graph_capture(self) -> None:
        """Warn when admitted decode concurrency far outruns CUDA-graph coverage.

        Decode above the covered range runs eager, which can cost more
        throughput than the extra concurrency buys; still valid at low load,
        hence a warning that names the knobs rather than a refusal.
        """
        capture_sizes = self._model_engine.cuda_graph_batch_sizes
        padding = self._model_engine.cuda_graph_padding_enabled
        if (not isinstance(capture_sizes, (list, tuple)) or not capture_sizes
                or not all(isinstance(s, int) for s in capture_sizes)):
            # CUDA graphs disabled, or the engine does not expose its capture
            # set.
            return
        if padding is True:
            # Padding rounds a decode batch up to the nearest captured size,
            # so everything up to the largest capture replays a graph.
            covered = max(capture_sizes)
        else:
            # Without padding a decode batch replays a graph only at an exactly
            # captured size, so the reliably covered range is the dense {1..n}
            # prefix of the capture set; above it ragged batches rarely match.
            covered = 0
            for size in sorted(set(capture_sizes)):
                if size != covered + 1:
                    break
                covered = size
        if covered <= 0:
            return
        if not (isinstance(self._max_batch_size, int)
                and self._max_batch_size > 0):
            return
        admissible = self._max_batch_size
        if admissible <= self._CUDA_GRAPH_CAPTURE_WARN_FACTOR * covered:
            return
        logger.warning(
            f"The engine admits up to ~{admissible} concurrent decode "
            f"requests (scheduler max_batch_size={self._max_batch_size}), but "
            f"captured CUDA graphs only cover decode "
            f"batches up to {covered} (largest capture "
            f"{max(capture_sizes)}, enable_padding="
            f"{bool(padding)}). Decode batches above {covered} run in eager "
            f"mode with a large per-iteration latency penalty, which can "
            f"cost more throughput than the added concurrency buys. Raise "
            f"cuda_graph_config.max_batch_size (or add larger "
            f"cuda_graph_config.batch_sizes) and set "
            f"cuda_graph_config.enable_padding=True so ragged batches round "
            f"up to a captured size, or lower max_batch_size if decode above "
            f"{covered} concurrent requests is not intended.")

    def _split_kv_cache_budget_for_draft(
        self,
        budget_attr: str,
        target_kv_cache_config: Optional[KvCacheConfig] = None,
        draft_kv_cache_config: Optional[KvCacheConfig] = None,
    ) -> tuple[KvCacheConfig, Optional[KvCacheConfig]]:
        """Split a byte budget (attribute on ``KvCacheConfig``) between target
        and draft KV caches.

        Splits the value of ``target_kv_cache_config.<budget_attr>`` using the
        affine target/draft cache costs, then returns cloned target and draft
        configs containing their respective shares.

        The input target config and the creator's base config are not mutated.
        When the split is not applicable (the budget is not set, or the
        per-manager cache costs are unavailable), the input configs are returned
        unchanged.

        The affine fixed (intercept) cost models GPU-resident state (e.g. mamba
        SSM state). It is only charged against ``max_gpu_total_bytes``; for any
        other budget (e.g. ``host_cache_size``, which is host offload memory the
        GPU-resident state never occupies) the intercept is dropped so the split
        stays proportional to the per-token cost.

        When the split is *infeasible* (the combined fixed cost exhausts the
        budget while either manager has a per-token cost, or exceeds it)
        the shortfall is fatal: both managers need their fixed state resident in
        GPU memory, so the run would OOM. It raises ``ResourceError`` rather than
        silently producing an unusable config. A defensive degrade-to-zero path
        for non-GPU budgets remains so the draft never silently inherits the full
        budget and double-allocates it.
        """
        target_kv_cache_config = (target_kv_cache_config
                                  if target_kv_cache_config is not None else
                                  self._kv_cache_config)
        total_budget = getattr(target_kv_cache_config, budget_attr) or 0
        if total_budget <= 0:
            return target_kv_cache_config, draft_kv_cache_config

        cache_costs = self._get_target_and_draft_cache_costs(
            target_kv_cache_config, include_request_cost=True)
        if cache_costs is None:
            if budget_attr == "max_gpu_total_bytes":
                draft_kv_cache_config = self._bound_unsplit_v2_draft_by_tokens(
                    total_budget, target_kv_cache_config, draft_kv_cache_config)
            return target_kv_cache_config, draft_kv_cache_config
        target_kv, draft_kv = cache_costs

        # The fixed (intercept) cost models GPU-resident state such as mamba SSM
        # state; it does not consume host offload memory. When splitting a
        # non-GPU budget (e.g. host_cache_size), drop the intercept so the split
        # stays proportional to the per-token (slope) cost instead of being
        # spuriously starved by a GPU-only fixed cost. The per-request
        # estimates are dropped with it: only the GPU pool caps live
        # concurrency and only its allocator enforces quota floors, so offload
        # tiers keep the per-token proportional split.
        if budget_attr != "max_gpu_total_bytes":
            target_kv = CacheCost(slope=target_kv.slope)
            draft_kv = CacheCost(slope=draft_kv.slope)

        shares = self._compute_draft_budget_shares(total_budget, target_kv,
                                                   draft_kv)
        if shares is None:
            # The split cannot provide each manager with usable GPU capacity.
            intercept_total = target_kv.intercept + draft_kv.intercept
            if budget_attr == "max_gpu_total_bytes":
                # A GPU budget that cannot even fit the combined fixed cost is
                # fatal: both managers need their fixed state resident in GPU
                # memory, so the run would OOM. Fail fast with actionable
                # guidance rather than producing an unusable zero-budget draft.
                raise ResourceError(
                    f"KV cache GPU budget ({total_budget / GB:.2f} GiB) is "
                    f"insufficient after the combined fixed cost "
                    f"({intercept_total / GB:.2f} GiB, e.g. SWA or mamba state) "
                    f"for target+draft. Increase free_gpu_memory_fraction or "
                    f"max_gpu_total_bytes, or reduce max_batch_size (the fixed "
                    f"cost scales with batch size).")
            # Defensive: non-GPU budgets zero out the intercept above, so with a
            # positive budget this branch is currently unreachable for them. It
            # remains as a safety net guaranteeing that, should a non-GPU budget
            # ever carry a fixed cost it cannot fit, we degrade gracefully rather
            # than letting both managers inherit the full budget and
            # double-allocate it: keep the full budget on the target and zero the
            # draft's share for this attribute.
            logger.warning(
                f"Cannot split KV cache {budget_attr} between target and draft; "
                f"assigning the draft a zero {budget_attr} budget to avoid "
                f"double-allocating the full budget.")
            if draft_kv_cache_config is None:
                draft_kv_cache_config = target_kv_cache_config.model_copy()
            else:
                draft_kv_cache_config = draft_kv_cache_config.model_copy()
            setattr(draft_kv_cache_config, budget_attr, 0)
            return target_kv_cache_config, draft_kv_cache_config
        target_budget, draft_budget = shares

        # The proportional split assumes the draft pool holds as many tokens as
        # the target pool. A disaggregated generation worker never runs the
        # prompt forward, so an external drafter there only stores the tokens
        # generated on this worker; TLLM_DRAFT_KV_GPU_BUDGET_GIB caps the
        # draft's GPU share and hands the rest to the target pool.
        draft_cap_gib = os.environ.get("TLLM_DRAFT_KV_GPU_BUDGET_GIB")
        if draft_cap_gib and budget_attr == "max_gpu_total_bytes":
            try:
                cap_gib = float(draft_cap_gib)
            except ValueError as e:
                raise ValueError(
                    "TLLM_DRAFT_KV_GPU_BUDGET_GIB must be a number of GiB, got "
                    f"{draft_cap_gib!r}") from e
            # Reject NaN too: it fails every comparison below.
            if not cap_gib > 0:
                raise ValueError(
                    "TLLM_DRAFT_KV_GPU_BUDGET_GIB must be positive, got "
                    f"{draft_cap_gib!r}")
            draft_cap = draft_kv.intercept + int(cap_gib * GB)
            if draft_kv.quota_per_request is not None:
                # The allocator raises the draft quota to one request's floor
                # regardless of the split (see _compute_draft_budget_shares),
                # so a lower cap would silently overcommit the target's share.
                draft_cap = max(draft_cap,
                                draft_kv.intercept + draft_kv.quota_per_request)
            if draft_cap < draft_budget:
                logger.info(
                    f"Capping the draft KV cache GPU budget at "
                    f"{draft_cap / GB:.2f} GiB (TLLM_DRAFT_KV_GPU_BUDGET_GIB="
                    f"{draft_cap_gib}); the proportional share was "
                    f"{draft_budget / GB:.2f} GiB.")
                draft_budget = draft_cap
                target_budget = total_budget - draft_budget

        logger.info(
            f"Splitting KV cache {budget_attr}: total={total_budget / GB:.2f} GiB, "
            f"target={target_budget / GB:.2f} GiB ({target_kv}), "
            f"draft={draft_budget / GB:.2f} GiB ({draft_kv})")

        split_target_kv_cache_config = target_kv_cache_config.model_copy()
        setattr(split_target_kv_cache_config, budget_attr, target_budget)
        if draft_kv_cache_config is None:
            split_draft_kv_cache_config = target_kv_cache_config.model_copy()
        else:
            split_draft_kv_cache_config = draft_kv_cache_config.model_copy()
        setattr(split_draft_kv_cache_config, budget_attr, draft_budget)
        return split_target_kv_cache_config, split_draft_kv_cache_config

    def _is_encoder_decoder(self) -> bool:
        return self._model_engine.model.model_config.is_encoder_decoder

    @staticmethod
    def _get_config_int_attr(config, names: tuple[str, ...]) -> Optional[int]:
        for name in names:
            value = getattr(config, name, None)
            if isinstance(value, int):
                return value
        return None

    def _get_cross_kv_cache_layout(
        self,
        fallback_max_seq_len: Optional[int] = None
    ) -> tuple[int, int, int, int]:
        """Return decoder-layer count and encoder KV geometry for cross cache."""
        config = self._model_engine.model.model_config.pretrained_config

        num_layers = self._get_config_int_attr(
            config,
            ("num_decoder_layers", "decoder_layers", "num_hidden_layers",
             "num_layers"),
        )
        if num_layers is None:
            raise ValueError(
                "Unable to determine decoder layer count for cross KV cache.")

        encoder_num_heads = self._get_config_int_attr(
            config,
            ("encoder_num_heads", "encoder_attention_heads", "num_heads",
             "num_attention_heads"),
        )
        if encoder_num_heads is None:
            raise ValueError(
                "Unable to determine encoder attention head count for cross KV cache."
            )

        num_kv_heads = self._get_config_int_attr(
            config,
            ("encoder_num_kv_heads", "encoder_num_key_value_heads",
             "encoder_attention_heads", "encoder_num_heads",
             "num_key_value_heads", "num_heads", "num_attention_heads"),
        )
        if num_kv_heads is None:
            num_kv_heads = encoder_num_heads

        encoder_hidden_size = self._get_config_int_attr(
            config, ("encoder_hidden_size", "d_model", "hidden_size"))
        if encoder_hidden_size is None:
            raise ValueError(
                "Unable to determine encoder hidden size for cross KV cache.")

        head_dim = self._get_config_int_attr(
            config,
            ("encoder_head_size", "encoder_head_dim", "d_kv"),
        )
        if head_dim is None:
            head_dim = encoder_hidden_size // encoder_num_heads

        max_seq_len = fallback_max_seq_len or self._max_seq_len
        input_processor = self._model_engine.input_processor
        # max_input_len bounds the prompt, which is the encoder input only for
        # token encoders (BART/T5). A feature encoder (e.g. Whisper) takes the
        # prompt as the decoder prefix and emits a model-defined number of
        # positions, so max_input_len must not cap its cross pool.
        if getattr(input_processor, "requires_encoder_features", False):
            # The input processor stamps this length on every request, and the
            # cross pool allocates blocks from it.
            encoder_output_len = getattr(input_processor, "encoder_output_len",
                                         None)
            if encoder_output_len is not None:
                encoder_output_len = int(encoder_output_len)
                if max_seq_len < encoder_output_len:
                    raise ValueError(
                        f"max_seq_len ({max_seq_len}) is smaller than the "
                        f"{encoder_output_len} encoder positions every request "
                        "of this model produces, so the encoder pass and the "
                        "cross-attention KV cache cannot hold them. Leave "
                        "max_seq_len unset or set it to at least "
                        f"{encoder_output_len}.")
                return num_layers, num_kv_heads, head_dim, encoder_output_len
        else:
            max_input_len = getattr(self._llm_args, "max_input_len", None)
            if isinstance(max_input_len, int) and max_input_len > 0:
                max_seq_len = max_input_len
        encoder_limit = self._get_config_int_attr(
            config,
            ("max_encoder_input_len", "encoder_max_input_length",
             "max_encoder_position_embeddings",
             "encoder_max_position_embeddings", "max_position_embeddings",
             "n_positions"),
        )
        if encoder_limit is not None:
            max_seq_len = min(max_seq_len, encoder_limit)

        return num_layers, num_kv_heads, head_dim, max_seq_len

    def _get_cross_kv_size_per_token(self) -> int:
        """Estimate bytes/token for the encoder-decoder cross-attention pool."""
        from types import SimpleNamespace

        model_config = self._get_unquantized_kv_model_config(
            self._model_engine.model.model_config)
        config = model_config.pretrained_config
        (num_layers, num_kv_heads, head_dim,
         _) = self._get_cross_kv_cache_layout()
        num_attention_heads = self._get_config_int_attr(
            config,
            ("encoder_num_heads", "encoder_attention_heads", "num_heads",
             "num_attention_heads"),
        )
        hidden_size = self._get_config_int_attr(
            config, ("encoder_hidden_size", "d_model", "hidden_size"))
        proxy_model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(
                num_key_value_heads=num_kv_heads,
                num_attention_heads=num_attention_heads,
                hidden_size=hidden_size,
                head_dim=head_dim,
            ),
            quant_config=model_config.quant_config,
        )
        return self._kv_cache_manager_cls.get_cache_size_per_token(
            proxy_model_config,
            self._mapping,
            tokens_per_block=self._tokens_per_block,
            num_layers=num_layers,
        )

    def _split_kv_cache_budget_for_cross(
        self,
        kv_cache_config: Optional[KvCacheConfig] = None,
    ) -> tuple[KvCacheConfig, KvCacheConfig]:
        """Split enc-dec KV cache budgets between self and cross pools.

        The cross manager must exist for every encoder-decoder runtime. During
        both estimation and final construction, split the same memory-derived
        budget sources used by the legacy TRT path: the free-memory fraction,
        any explicit ``max_gpu_total_bytes`` override, and any explicit host
        cache budget. V1 derives each pool's token capacity from its own byte
        budget and cache cost, capped by any user-provided ``max_tokens``.
        V2 consumes byte budgets directly and retains the user token cap.
        The creator's base config is not mutated.
        """
        base_kv_cache_config = (kv_cache_config if kv_cache_config is not None
                                else self._kv_cache_config)
        fraction = base_kv_cache_config.cross_kv_cache_fraction
        if fraction is None:
            raise ValueError("Encoder-decoder models require "
                             "cross_kv_cache_fraction to size the cross "
                             "KV cache pool.")

        self_kv_cache_config = base_kv_cache_config.model_copy()
        # The self-attention manager owns the rank's remote level and donation.
        cross_kv_cache_config = base_kv_cache_config.model_copy(
            update={"remote_cache_config": None})
        split_any_budget = False

        free_fraction = base_kv_cache_config.free_gpu_memory_fraction
        if free_fraction is not None:
            cross_fraction = free_fraction * fraction
            self_fraction = free_fraction - cross_fraction
            logger.info(
                "Splitting encoder-decoder free GPU memory fraction: "
                f"total={free_fraction:.3f}, self={self_fraction:.3f}, cross={cross_fraction:.3f}"
            )
            self_kv_cache_config.free_gpu_memory_fraction = self_fraction
            cross_kv_cache_config.free_gpu_memory_fraction = cross_fraction
            split_any_budget = True

        total_budget = base_kv_cache_config.max_gpu_total_bytes
        if total_budget is not None and total_budget > 0:
            cross_budget = int(total_budget * fraction)
            self_budget = total_budget - cross_budget
            logger.info(
                f"Splitting KV cache budget for encoder-decoder: "
                f"total={total_budget / GB:.2f} GiB, "
                f"self={self_budget / GB:.2f} GiB ({1 - fraction:.0%}), "
                f"cross={cross_budget / GB:.2f} GiB ({fraction:.0%})")
            self_kv_cache_config.max_gpu_total_bytes = self_budget
            cross_kv_cache_config.max_gpu_total_bytes = cross_budget
            if not self._is_kv_cache_manager_v2:
                self_cost = self._get_kv_size_per_token(self_kv_cache_config,
                                                        include_cross=False)
                cross_cost = CacheCost.from_raw(
                    self._get_cross_kv_size_per_token())
                for pool_config, cost in (
                    (self_kv_cache_config, self_cost),
                    (cross_kv_cache_config, cross_cost),
                ):
                    max_tokens = cost.tokens_for_budget(
                        pool_config.max_gpu_total_bytes)
                    if self._max_kv_tokens_in is not None:
                        max_tokens = min(max_tokens, self._max_kv_tokens_in)
                    pool_config.max_tokens = max_tokens
                    # The byte budget already includes the free-memory
                    # fraction. Do not apply it again after allocating the
                    # other pool has reduced the available GPU memory.
                    pool_config.free_gpu_memory_fraction = None
            split_any_budget = True

        host_cache_size = base_kv_cache_config.host_cache_size
        if host_cache_size is not None and host_cache_size > 0:
            cross_host_cache_size = int(host_cache_size * fraction)
            self_host_cache_size = host_cache_size - cross_host_cache_size
            logger.info(
                f"Splitting KV cache host budget for encoder-decoder: "
                f"total={host_cache_size / GB:.2f} GiB, "
                f"self={self_host_cache_size / GB:.2f} GiB ({1 - fraction:.0%}), "
                f"cross={cross_host_cache_size / GB:.2f} GiB ({fraction:.0%})")
            self_kv_cache_config.host_cache_size = self_host_cache_size
            cross_kv_cache_config.host_cache_size = cross_host_cache_size
            split_any_budget = True

        if not split_any_budget:
            raise ValueError("Unable to size the encoder-decoder cross KV "
                             "cache pool: neither free_gpu_memory_fraction nor "
                             "max_gpu_total_bytes nor host_cache_size is "
                             "available.")

        return self_kv_cache_config, cross_kv_cache_config

    def _create_cross_kv_cache_manager(
        self,
        cross_kv_cache_config: KvCacheConfig,
        estimating_kv_cache: bool = False,
        fallback_max_seq_len: Optional[int] = None,
    ) -> KVCacheManager:
        """Create a KV cache manager for the cross-attention pool.

        The cross pool stores encoder K/V projections that are written once
        during the first decoder context step and read on every subsequent
        decoder generation step. It uses ``CacheType.CROSS`` with decoder
        layer count but encoder-side KV geometry.

        The self-attention and cross-attention pools use the same manager
        class to share the runtime ABI and scheduler integration. Both use
        ``KVCacheManagerV2`` by default.

        CrossAttention writes model-dtype K/V, regardless of the self-attention
        KV quantization. Use the same unquantized config as the cost estimate.
        """
        (num_layers, num_kv_heads, head_dim,
         max_seq_len) = self._get_cross_kv_cache_layout(fallback_max_seq_len)
        estimating_kv_cache = estimating_kv_cache and not self._skip_est
        model_config = self._model_engine.model.model_config
        cross_model_config = self._get_unquantized_kv_model_config(model_config)
        if cross_model_config is not model_config and not estimating_kv_cache:
            model_dtype = torch_dtype_to_str(model_config.torch_dtype)
            kv_quant_algo = model_config.quant_config.kv_cache_quant_algo
            logger.info_once(
                f"Cross-attention KV cache uses model dtype {model_dtype} "
                f"instead of {kv_quant_algo}; decoder self-attention KV cache "
                "quantization is unchanged.",
                key=f"cross_kv_cache_dtype_{model_dtype}_{kv_quant_algo}")
        return _create_kv_cache_manager(
            model_engine=self._model_engine,
            model_config=cross_model_config,
            kv_cache_manager_cls=self._kv_cache_manager_cls,
            mapping=self._mapping,
            kv_cache_config=cross_kv_cache_config,
            tokens_per_block=self._tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=self._max_batch_size,
            gen_preemption_headroom=self._gen_preemption_headroom,
            spec_config=None,
            sparse_attention_config=None,
            max_num_tokens=self._max_num_tokens,
            max_beam_width=1,
            max_copy_beam_width=self._max_beam_width,
            kv_connector_manager=None,
            estimating_kv_cache=estimating_kv_cache,
            execution_stream=self._execution_stream,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.CROSS,
        )

    def _needs_gpu_kv_cache_budget_split(
        self,
        max_seq_len: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
    ) -> bool:
        """Whether max_gpu_total_bytes must be split per manager."""
        if self._is_kv_cache_manager_v2:
            return self._should_create_separate_draft_kv_cache()
        kv_cache_config = (kv_cache_config if kv_cache_config is not None else
                           self._kv_cache_config)
        if uses_vswa_kv_cache_layout(kv_cache_config.max_attention_window):
            return True
        if not self._should_create_separate_draft_kv_cache():
            return False
        draft_windows = self._get_draft_max_attention_window(
            max_seq_len, kv_cache_config)
        return uses_vswa_kv_cache_layout(draft_windows)

    @classmethod
    def _drop_explicit_offload_tier_budgets(
            cls, kv_cache_config: Optional[KvCacheConfig]
    ) -> Optional[KvCacheConfig]:
        """Return a copy of the config with explicit offload budgets unset.

        Host sizing then falls to the V2 auto host tier policy, which matches
        the tier to the manager's own device quota; V1 builds no secondary pool.
        The disk tier is V2 only and has no auto policy, so dropping its budget
        leaves the tier out; so does dropping the remote cache config: the
        donation is placed before the probe (_start_remote_donation), the claim waits
        for the final build.
        """
        if kv_cache_config is None:
            return kv_cache_config
        dropped = {
            attr: None
            for attr in cls._OFFLOAD_TIER_BUDGET_ATTRS
            if getattr(kv_cache_config, attr)
        }
        if kv_cache_config.remote_cache_config is not None:
            dropped["remote_cache_config"] = None
        if not dropped:
            return kv_cache_config
        return kv_cache_config.model_copy(update=dropped)

    def _create_kv_cache_compression_manager(
        self,
        kv_cache_config: KvCacheConfig,
        has_separate_one_model_draft: bool = False
    ) -> Optional[KVCacheCompressionManager]:
        """Build the configured KV-cache compression manager.

        The cold-page codec provider is built once: the estimation build needs
        its first/last-N window too, and it loads the ModelOpt KV scales. The
        other managers are built per build, as the estimation one is shut down.
        """
        config = self._llm_args.kv_cache_compression_config
        model = getattr(self._model_engine, "model", None)
        model_codec = (runtime_hooks_of(model).cold_page_codec
                       if config is None else None)
        if model_codec is not None:
            # The model's own codec (RuntimeHooks.cold_page_codec), built once like the
            # configured cold-page provider against the unstripped config so estimation's
            # stripped offload budgets do not suppress a tier-dependent codec factory.
            if not self._cold_page_codec_provider_built:
                provider = model_codec(
                    getattr(self, "_kv_cache_config", None) or kv_cache_config)
                if (isinstance(provider, KVCacheCompressionManager) and
                        not provider.cold_page_codec_supports_disagg_generation
                        and self._is_disagg
                        and _disagg_role(self._llm_args) == "generation"):
                    logger.warning(
                        f"Skipping {provider.config.algorithm} cold-page codec on a "
                        "disaggregated generation worker")
                    provider = None
                self._cold_page_codec_provider = provider
                self._cold_page_codec_provider_built = True
            return self._cold_page_codec_provider
        if config is None or config.algorithm != "quantization_for_cold_page":
            return create_kv_cache_compression_manager(
                config,
                model_engine=self._model_engine,
                kv_cache_config=kv_cache_config,
                is_disagg=self._is_disagg,
                has_independent_draft_kv_cache=has_separate_one_model_draft)
        if not self._cold_page_codec_provider_built:
            self._cold_page_codec_provider = create_kv_cache_compression_manager(
                config,
                model_engine=self._model_engine,
                kv_cache_config=kv_cache_config)
            self._cold_page_codec_provider_built = True
        return self._cold_page_codec_provider

    def build_managers(self,
                       resources: Dict,
                       estimating_kv_cache: bool = False) -> None:
        """Construct KV caches for model and draft model (if applicable)."""
        if self._skip_est:
            self.configure_kv_cache_capacity()
        original_max_seq_len = self._max_seq_len

        # For encoder-decoder models, split the self/cross budgets first so
        # every enc-dec build creates a real cross pool.  This must happen
        # before any draft split so that the draft split operates on the
        # already-reduced self-pool budget.
        self_kv_cache_config = self._kv_cache_config
        cross_kv_cache_config = None
        if self._is_encoder_decoder():
            self_kv_cache_config, cross_kv_cache_config = self._split_kv_cache_budget_for_cross(
            )

        has_separate_one_model_draft = self._should_create_separate_draft_kv_cache(
        )
        # One term per axis: a draft pool exists to pair with, block reuse is on,
        # and the span is known. Anything outside keeps its unpaired path.
        self._joint_kv_cache_reuse = (has_separate_one_model_draft and
                                      self_kv_cache_config.enable_block_reuse
                                      and self._joint_reuse_supported())

        # Estimation managers are throwaway probes whose pools only hold dummy
        # requests, so an explicit offload tier would reserve capacity the probe
        # cannot fill. Encoder-decoder runs skip estimation, so dropping the
        # cross budgets is defensive.
        if estimating_kv_cache:
            self_kv_cache_config = self._drop_explicit_offload_tier_budgets(
                self_kv_cache_config)
            if getattr(getattr(self, "_kv_connector_manager", None),
                       "accepts_cache_tiers_below_gpu", False) is True:
                # Such a connector would give each probe the automatic host
                # tier, which pins host memory sized like the device quota.
                self_kv_cache_config = self_kv_cache_config.model_copy(
                    update={"host_cache_size": 0})
            cross_kv_cache_config = self._drop_explicit_offload_tier_budgets(
                cross_kv_cache_config)
            if not self._skip_est:
                self._start_remote_donation()

        # Split combined KV cache budgets before creating managers.
        draft_kv_cache_config = None
        if has_separate_one_model_draft:
            # The GPU split applies when each manager sizes its pools from
            # max_gpu_total_bytes (V2 and V1 VSWA). V1 non-VSWA and estimation
            # size GPU pools from a shared max_tokens instead.
            needs_gpu_split = (not estimating_kv_cache
                               and self._needs_gpu_kv_cache_budget_split(
                                   original_max_seq_len, self_kv_cache_config))
            if needs_gpu_split:
                from .kv_cache.kv_cache_manager_v2 import _raise_on_every_rank

                split_error: Optional[Exception] = None
                try:
                    self_kv_cache_config, draft_kv_cache_config = (
                        self._split_kv_cache_budget_for_draft(
                            "max_gpu_total_bytes", self_kv_cache_config,
                            draft_kv_cache_config))
                except Exception as error:
                    split_error = error
                _raise_on_every_rank(
                    split_error,
                    self._mapping,
                    "Splitting KV cache GPU budget between target and draft",
                )
            for budget_attr in self._OFFLOAD_TIER_BUDGET_ATTRS:
                self_kv_cache_config, draft_kv_cache_config = (
                    self._split_kv_cache_budget_for_draft(
                        budget_attr, self_kv_cache_config,
                        draft_kv_cache_config))

        # Estimation managers are throwaway probes; the real build or in-place
        # expansion that follows runs the check against the same engine and
        # scheduler settings.
        if not estimating_kv_cache:
            self._warn_if_admitted_concurrency_outruns_graph_capture()

        compression_manager = self._create_kv_cache_compression_manager(
            self_kv_cache_config, has_separate_one_model_draft)
        cold_page_codec_provider = (
            compression_manager if compression_manager is not None
            and compression_manager.provides_cold_page_codec else None)

        # The early donation goes to the final target, which owns it; a separate draft only waits for it.
        early_donor = None if estimating_kv_cache else self._remote_donor
        kv_cache_manager = self._create_kv_cache_manager(
            estimating_kv_cache,
            kv_cache_config_override=self_kv_cache_config,
            cold_page_codec_provider=cold_page_codec_provider,
            remote_donor=early_donor,
        )
        if not estimating_kv_cache:
            # The manager owns it now, or the donation it started itself when the estimation was skipped; kept only
            # to mark it should startup fail after this. The draft waits for either and does not charge it again.
            if early_donor is None:
                early_donor = getattr(kv_cache_manager, "remote_donor", None)
            self._handed_remote_donor, self._remote_donor = early_donor, None
        try:
            draft_kv_cache_manager, cross_kv_cache_manager = (
                self._build_secondary_managers(
                    has_separate_one_model_draft, original_max_seq_len,
                    estimating_kv_cache, self_kv_cache_config,
                    draft_kv_cache_config, cross_kv_cache_config,
                    cold_page_codec_provider, early_donor))
        except BaseException as error:
            # Nothing holds the target manager yet: withdraw its donation with the failure marker, then shut it down.
            if not estimating_kv_cache:
                self.close_remote_donor(error)
            if kv_cache_manager is not None:
                kv_cache_manager.shutdown()
            raise

        # Carry the fp8 context-MLA workspace admission cap (computed in configure_kv_cache_capacity) onto
        # the real KV manager so the scheduler reads it directly instead of re-deriving from pool layout.
        # The estimation build reserves nothing and runs throwaway fresh-prefill dummies, so leave the
        # attribute unset there (PyExecutor._get_ctx_mla_kv_len_cap does not cap during warmup).
        if not estimating_kv_cache and kv_cache_manager is not None:
            kv_cache_manager.fp8_ctx_mla_kv_len_cap = self._fp8_ctx_mla_kv_len_cap

        # Each pool is a separate allocation, usually the largest in the
        # process, so the memory monitor is handed the managers here, where
        # they are built. They are dropped from it before they are shut down
        # (PyExecutor._shutdown_resource_managers, teardown_managers). A draft
        # model that shares the target's manager is skipped so the pool is
        # not counted twice. Providers hold the managers weakly.
        _register_kv_cache_monitor_providers(kv_cache_manager,
                                             draft_kv_cache_manager,
                                             cross_kv_cache_manager)

        if estimating_kv_cache and self._profile_sparse_decode:
            # Creating the executor runs the generation shapes, tuner and graph captures.
            self._decode_profile_start_bytes = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

        resources[ResourceManagerType.KV_CACHE_MANAGER] = kv_cache_manager
        resources[
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER] = draft_kv_cache_manager
        resources[
            ResourceManagerType.CROSS_KV_CACHE_MANAGER] = cross_kv_cache_manager
        if (compression_manager is not None
                and compression_manager.uses_iteration_lifecycle):
            resources[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER] = (
                compression_manager)

    def _build_secondary_managers(
        self, has_separate_one_model_draft: bool, original_max_seq_len: int,
        estimating_kv_cache: bool, self_kv_cache_config: KvCacheConfig,
        draft_kv_cache_config: Optional[KvCacheConfig],
        cross_kv_cache_config: Optional[KvCacheConfig],
        cold_page_codec_provider: Optional[object],
        early_donor: Optional["RemoteMemDonor"]
    ) -> tuple[Optional["BaseResourceManager"],
               Optional["BaseResourceManager"]]:
        """The one-model draft and encoder-decoder cross managers built beside the target; the draft waits for
        `early_donor`, the target's donation, before measuring host memory."""
        draft_kv_cache_manager = None
        draft_build_kv_cache_config = (draft_kv_cache_config
                                       if draft_kv_cache_config is not None else
                                       self_kv_cache_config)

        # One-model speculative decoding with different KV layouts
        if has_separate_one_model_draft:
            draft_kv_cache_manager = self._create_one_model_draft_kv_cache_manager(
                original_max_seq_len,
                estimating_kv_cache,
                kv_cache_config_override=draft_build_kv_cache_config,
                cold_page_codec_provider=cold_page_codec_provider,
                remote_donor=early_donor)

        # Encoder-decoder cross-attention pool
        cross_kv_cache_manager = None
        if cross_kv_cache_config is not None:
            if early_donor is not None:
                # Without the estimation, the target started its donation in the background. The cross manager
                # does not own it (it gets no remote config) but sizes its automatic host tier from free host
                # memory, so measure with the donation placed.
                early_donor.wait_started()
            cross_kv_cache_manager = self._create_cross_kv_cache_manager(
                cross_kv_cache_config, estimating_kv_cache,
                original_max_seq_len)
        return draft_kv_cache_manager, cross_kv_cache_manager

    def _start_remote_donation(self) -> None:
        """Start this rank's donation for the final target manager, once, and wait until it is placed or failed."""
        remote_config = self._kv_cache_config.remote_cache_config
        if (remote_config is None or remote_config.donor is None
                or self._remote_donor is not None):
            return
        from .kv_cache.kv_cache_manager_v2 import (_donor_ranks,
                                                   _donor_skipped_for_rank)
        if _donor_skipped_for_rank(self._mapping, remote_config):
            logger.info(f"KVCM2 remote donor: skipping early donation on rank "
                        f"{self._mapping.rank} (not in donor.ranks="
                        f"{sorted(_donor_ranks(remote_config) or ())})")
            return
        from .kv_cache.remote_donor import start_donation
        kv_config = self._kv_cache_config
        strict_host_tier = (kv_config.host_cache_bind_to_gpu_numa_node
                            and kv_config.host_cache_size != 0)
        self._remote_donor = start_donation(
            remote_config,
            torch.cuda.current_device(),
            prefer_gpu_numa_node=not strict_host_tier,
        )
        # Placed before the estimation probe and its warmup take host memory, which would leave the donation short.
        self._remote_donor.wait_started()

    def close_remote_donor(self, error: Optional[BaseException] = None) -> None:
        """Withdraw a donation that no manager took over, leaving its failure marker when `error` is given. With `error`,
        a donation already handed to the final target manager is withdrawn and marked too; its later close is a no-op."""
        donor, self._remote_donor = self._remote_donor, None
        if donor is None and error is not None:
            donor, self._handed_remote_donor = self._handed_remote_donor, None
        if donor is not None:
            donor.close(error)

    def can_reuse_kv_cache_manager_after_estimation(
            self, resources: Dict, final_max_seq_len: int) -> bool:
        """Return whether the estimation-phase KVCacheManagerV2 may attempt expansion.

        When True, profiling can keep the existing VMM-backed KVCacheManagerV2
        alive for an in-place expansion attempt instead of immediately tearing
        down and constructing a second manager. Expansion can still be declined
        when the GPU allocation granularity changes or rejected by a tier
        resize; the caller then tears down and rebuilds the final managers.

        Args:
            resources: Mapping from ``ResourceManagerType`` to estimation-phase managers.
            final_max_seq_len: Final serving maximum sequence length.

        Returns:
            ``True`` when the estimation manager is compatible with an in-place
            attempt; ``False`` when profiling must release it before rebuilding.
        """
        if self._skip_est or not self._is_kv_cache_manager_v2:
            return False
        if _honours_guaranteed_no_evict(
                getattr(self._llm_args, "scheduler_config", None)):
            # The completion ledger is set up when the serving manager is
            # constructed; expanding the estimation build in place would keep it
            # without one.
            return False
        if self._llm_args.sleep_config is not None:
            # Under sleep mode, INIT_KV_CACHE runs outside virtual_memory_scope
            # ("_no_capture_init_kv_cache"), so any auxiliary torch tensors
            # allocated during estimation construction would not be tagged under
            # ExecutorMemoryType.KV_CACHE. Keep the final build under KV_CACHE.
            return False
        if (self._is_disagg and self._mapping.pp_size > 1
                and self._kv_cache_config.enable_block_reuse):
            # Disagg PP with block reuse uses DisaggPPTerminationHandler, whose
            # termination ring frees the final profiling requests one round late;
            # those caches remain open at profiling shutdown, so keep rebuild.
            return False
        if self._is_encoder_decoder(
        ) or self._should_create_separate_draft_kv_cache():
            return False
        if self._llm_args.kv_cache_compression_config is not None:
            return False
        if getattr(self._speculative_config, "enable_confidence_scheduling",
                   False):
            return False
        kv_cache_manager = resources.get(ResourceManagerType.KV_CACHE_MANAGER)
        if type(kv_cache_manager) is not KVCacheManagerV2:
            return False
        if resources.get(
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER) is not None:
            return False
        if resources.get(
                ResourceManagerType.CROSS_KV_CACHE_MANAGER) is not None:
            return False
        if resources.get(
                ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER) is not None:
            return False

        # Reconstruct the final config view that build_managers(..., False)
        # would see so we don't reuse a manager whose final build would derive
        # different per-layer windows or pool ratios.
        final_cfg = self._kv_cache_config.model_copy(
            update={
                "pool_ratio": self._pool_ratio_in,
                "avg_seq_len": self._avg_seq_len_in,
                "max_tokens": self._max_kv_tokens_in,
            })
        model_config = self._model_engine.model.model_config
        if _derive_v2_layer_type_attention_windows(
                final_cfg, type(kv_cache_manager), model_config,
                final_max_seq_len) is not None:
            return False

        return kv_cache_manager.can_expand_from_estimation(
            final_cfg,
            kv_connector_manager=self._kv_connector_manager,
            enable_stats=self._enable_kv_cache_stats(),
            kv_events_config=self._llm_args.kv_cache_config.kv_events_config,
            cold_page_codec_provider=None,
            remote_donor=self._remote_donor,
        )

    def expand_managers(self, resources: Dict, final_max_seq_len: int) -> bool:
        """Expand the preserved estimation-phase KVCacheManagerV2 in place.

        Args:
            resources: Resource dictionary holding the preserved ``KV_CACHE_MANAGER``.
            final_max_seq_len: Final serving maximum sequence length.

        Returns:
            ``True`` if expanded in place, or ``False`` if expansion was declined
            or a tier resize was rejected on any rank; the caller rebuilds.
        """
        kv_cache_manager = resources[ResourceManagerType.KV_CACHE_MANAGER]
        assert isinstance(kv_cache_manager, KVCacheManagerV2)
        self._max_seq_len = final_max_seq_len
        self._warn_if_admitted_concurrency_outruns_graph_capture()
        if not kv_cache_manager.expand_from_estimation(
                self._kv_cache_config,
                max_seq_len=final_max_seq_len,
        ):
            return False
        self._max_seq_len = kv_cache_manager.max_seq_len
        kv_cache_manager.fp8_ctx_mla_kv_len_cap = self._fp8_ctx_mla_kv_len_cap
        return True

    def teardown_managers(self, resources: Dict) -> None:
        """Clean up KV caches for model, draft model, and cross pool."""
        # The memory monitor stops reporting the pools being released. A
        # manager may outlive its shutdown, and V1 keeps reporting the bytes
        # it allocated.
        for manager_type in (ResourceManagerType.KV_CACHE_MANAGER,
                             ResourceManagerType.DRAFT_KV_CACHE_MANAGER,
                             ResourceManagerType.CROSS_KV_CACHE_MANAGER):
            monitor_providers.unregister_providers_of(
                resources.get(manager_type))
        key = ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
        compression_manager = resources.pop(key, None)
        # The executor already shut down extra managers that do not use KVCC bindings.
        if compression_manager is not None and (
                isinstance(compression_manager, KVCacheCompressionManager)
                or compression_manager
                is not self._llm_args.extra_resource_managers.get(key)):
            from ..kv_cache_compression.runtime import \
                release_compression_manager
            release_compression_manager(compression_manager,
                                        profiling_args=self._llm_args)
        kv_cache_manager = resources.pop(ResourceManagerType.KV_CACHE_MANAGER,
                                         None)
        if kv_cache_manager is not None:
            kv_cache_manager.shutdown()
        draft_kv_cache_manager = resources.pop(
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER, None)
        if draft_kv_cache_manager is not None:
            draft_kv_cache_manager.shutdown()
        cross_kv_cache_manager = resources.pop(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER, None)
        if cross_kv_cache_manager is not None:
            cross_kv_cache_manager.shutdown()


def _build_per_layer_num_kv_heads(
    num_key_value_heads: int,
    num_hidden_layers: int,
    spec_config: Optional[SpeculativeConfig] = None,
    draft_config: Optional[ModelConfig] = None,
) -> Union[int, List[int]]:
    """
    Returns:
        An int when all layers share the same num_kv_heads (common case),
        or a list of num_kv_heads (one entry per layer) when target and
        draft models differ.
    """
    if spec_config is None or draft_config is None:
        return num_key_value_heads

    from ..speculative.utils import get_num_spec_layers
    draft_pretrained = draft_config.pretrained_config
    draft_num_kv_heads = getattr(
        draft_pretrained, 'num_key_value_heads',
        getattr(draft_pretrained, 'num_attention_heads', None))

    if draft_num_kv_heads is None or draft_num_kv_heads == num_key_value_heads:
        return num_key_value_heads

    num_spec_layers = get_num_spec_layers(spec_config)
    logger.info(f"Per-layer KV heads for speculative decoding: "
                f"target={num_key_value_heads} x {num_hidden_layers} layers, "
                f"draft={draft_num_kv_heads} x {num_spec_layers} layers, "
                f"total={num_hidden_layers + num_spec_layers} layers")
    return [num_key_value_heads] * num_hidden_layers + [draft_num_kv_heads
                                                        ] * num_spec_layers


def _get_mamba_cache_layer_masks(
    mamba_params: MambaKVCacheParams,
    mapping: Mapping,
    spec_config: Optional[SpeculativeConfig],
    is_draft: bool,
) -> tuple[List[bool], List[bool]]:
    use_separate_draft_kv_cache = (
        not mapping.enable_attention_dp
        and should_use_separate_draft_kv_cache(spec_config))
    return mamba_params.get_layer_masks(
        is_draft=is_draft,
        use_separate_draft_kv_cache=use_separate_draft_kv_cache,
    )


def _validate_recurrent_manager_cls(
    kv_cache_manager_cls: type,
    recurrent_state_spec: "RecurrentStateSpec",
    config: object,
) -> None:
    """Reject a cache manager class that cannot hold the state a model declares.

    Args:
        kv_cache_manager_cls: The class about to be constructed.
        recurrent_state_spec: What the model class declares for ``config``.
        config: Pretrained config of the model.

    Raises:
        ValueError: The model declares no recurrent layer, or it declares
            recurrent layers and the class holds no recurrent state.
    """
    architectures = getattr(config, 'architectures', None)
    if not any(recurrent_state_spec.recurrent_layer_mask):
        raise ValueError(
            "A hybrid Mamba / linear-attention model without a recurrent "
            f"layer is not supported (architectures={architectures!r}).")
    if not (issubclass(kv_cache_manager_cls, BaseResourceManager)
            and kv_cache_manager_cls.keeps_recurrent_state):
        raise ValueError(
            f"{kv_cache_manager_cls.__name__} holds no recurrent state, but "
            f"the model declares recurrent layers (architectures={architectures!r})."
        )


def _arm_kv_cache_fast_paths(manager, model) -> None:
    """Apply model-specific V2 optimizations to both target and draft managers."""
    if not isinstance(manager, KVCacheManagerV2):
        return
    hooks = runtime_hooks_of(model)
    if hooks.kv_cache_gil_fast_path:
        manager.enable_gil_fast_path()
    if hooks.limit_per_layer_block_offsets:
        manager.limit_per_layer_block_offsets = True
    if hooks.retain_prefix_windows:
        manager.enable_prefix_window_retention()


def _honours_guaranteed_no_evict(
        scheduler_config: Optional[SchedulerConfig]) -> bool:
    """Whether the V2 scheduler runs GUARANTEED_NO_EVICT.

    Only an explicit setting counts: GUARANTEED_NO_EVICT is also the default
    policy, which KV cache manager V2 runs as MAX_UTILIZATION.
    """
    return (scheduler_config is not None
            and "capacity_scheduler_policy" in scheduler_config.model_fields_set
            and scheduler_config.capacity_scheduler_policy
            == CapacitySchedulerPolicy.GUARANTEED_NO_EVICT)


def _create_kv_cache_manager(
        model_engine: Optional[ModelEngine],
        kv_cache_manager_cls,
        mapping: Mapping,
        kv_cache_config: KvCacheConfig,
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        spec_config: Optional[SpeculativeConfig],
        sparse_attention_config: Optional[SparseAttentionConfig],
        max_num_tokens: int,
        max_beam_width: int,
        kv_connector_manager: Optional[KvCacheConnectorManager],
        max_copy_beam_width: Optional[int] = None,
        estimating_kv_cache: bool = False,
        enable_kv_cache_stats: bool = False,
        execution_stream: Optional[torch.cuda.Stream] = None,
        enable_locality_domains: bool = False,
        # Optional overrides for one-model draft case (when model_engine is None)
        model_config: Optional[ModelConfig] = None,
        dtype: Optional[torch.dtype] = None,
        is_draft: bool = False,
        layer_mask: Optional[List[bool]] = None,
        num_layers: Optional[int] = None,
        num_kv_heads: Optional[Union[int, List[int]]] = None,
        head_dim: Optional[Union[int, List[int]]] = None,
        kv_cache_type=None,
        is_disagg: bool = False,
        disable_overlap_scheduler: bool = False,
        cold_page_codec_provider: Optional[object] = None,
        kv_events_config: Optional[KVEventsConfig] = None,
        joint_kv_cache_reuse: bool = False,
        max_cuda_graph_batch_size: Optional[int] = None,
        enable_cuda_graph: bool = True,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        shared_draft_block_width: Optional[int] = None,
        remote_donor: Optional["RemoteMemDonor"] = None,
        gen_preemption_headroom: int = 0,
        gen_completion_reservation: bool = False,
        guaranteed_no_evict: bool = False,
        numa_local_pinned_buffers: bool = False,
        **draft_cache_kwargs) -> KVCacheManager:
    """
    Args:
        enable_cuda_graph: Whether the model runs decode CUDA graphs. A V2
            manager counts the buffers of the graphs' attention metadata only
            when it is True.
        draft_cache_kwargs: ``draft_*`` keyword arguments a manager class
            declares for a unified standalone draft cache
            (``unified_draft_cache_kwargs``); empty otherwise.

    Returns:
        A KVCacheManager instance for the given model engine or model config
    """
    if cold_page_codec_provider is not None and not issubclass(
            kv_cache_manager_cls, KVCacheManagerV2):
        raise ValueError(
            "Cold-page quantization requires the resolved KV cache manager "
            f"to be KVCacheManagerV2; selected {kv_cache_manager_cls.__name__}")

    def construct_manager(*args: Any,
                          **kwargs: Any) -> KVCacheManager | KVCacheManagerV2:
        """Preserve auxiliary allocations only for the selected native V2 manager."""
        with (preserve_contents()
              if issubclass(kv_cache_manager_cls, KVCacheManagerV2) else
              contextlib.nullcontext()):
            return kv_cache_manager_cls(*args, **kwargs)

    if (estimating_kv_cache
            and issubclass(kv_cache_manager_cls, KVCacheManagerV2)
            and kv_cache_config.pool_ratio is None
            and kv_cache_config.avg_seq_len is not None
            and kv_cache_config.avg_seq_len > max_seq_len):
        # Estimation can build multiple managers from the same temporary
        # config. The first manager may reduce max_seq_len to fit max_tokens,
        # so later draft/cross managers need a per-manager workload length.
        # Keep the shared config untouched because it is restored after
        # estimation.
        kv_cache_config = kv_cache_config.model_copy(
            update={"avg_seq_len": max_seq_len})

    # Extract config from model_engine or use provided model_config
    if model_config is not None:
        config = model_config.pretrained_config
        quant_config = model_config.quant_config
        _model_config = model_config
    else:
        config = model_engine.model.model_config.pretrained_config
        quant_config = model_engine.model.model_config.quant_config
        _model_config = model_engine.model.model_config

    if dtype is None:
        dtype = model_engine.model.config.torch_dtype

    if kv_cache_type is None:
        kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF

    hidden_size = config.hidden_size

    model_layer_specs = _get_kv_cache_layer_specs(_model_config)
    if model_layer_specs:
        head_dim = [spec.head_dim for spec in model_layer_specs]
        num_key_value_heads = [spec.num_kv_heads for spec in model_layer_specs]
    else:
        num_attention_heads = config.num_attention_heads
        num_key_value_heads = num_kv_heads if num_kv_heads is not None else getattr(
            config, 'num_key_value_heads', num_attention_heads)
        if not isinstance(head_dim, int):
            head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = hidden_size // num_attention_heads
    # Derive per-layer max_attention_window for any model that publishes a
    # mixed sliding/full `layer_types` schedule (Gemma4 hybrid included) so V2
    # creates separate pool groups for sliding vs full-attention layers;
    # otherwise every layer lands in one full-context pool and the bounded
    # layers keep blocks they can never read.  Sliding layers get the model's
    # `sliding_window`, full layers `max_seq_len`; V2 then evicts old blocks
    # once kv_len exceeds the window (only ~ceil(sliding_window/page_size)
    # blocks per sequence for sliding layers), and FlashInfer's prepare()
    # picks up the smaller per-pool block count automatically.  Gemma4 hybrid
    # always resolves to KVCacheManagerV2 (see _non_hybrid_kv_cache_manager_cls),
    # so the V2 guard never excludes it.  A user-supplied max_attention_window
    # always wins.  `_derive_v2_layer_type_attention_windows` applies the same
    # rules in the creator's static cost model, so the budget split sizes the
    # manager from the windows it is built with; it also keeps the default
    # when a configured `pool_ratio` does not match the derived layer groups.
    # Skip derivation for the one-model draft manager: (1) in one-model
    # spec-decode the KV memory budget is already split between target and
    # draft, so VSWA sizing here would size each window pool from the unsplit
    # free-memory budget; (2) draft layers live at global indices past the
    # target's num_hidden_layers, so _project_max_attention_window_vec would
    # wrap them back onto pattern[0]. The draft config sets
    # max_attention_window=None to opt out, not to request derivation.
    # The cross-attention pool holds encoder-side KV that the decoder's
    # `layer_types` do not describe, so it keeps the default too.
    # Keep estimation storage full-context unless distinct page layouts require
    # windowed storage (Gemma4). Enable automatic windowing for the final manager.
    derived_windows = None
    if (not is_draft
            and not (kv_cache_manager_cls is KVCacheManagerV2 and layer_specs)
            and kv_cache_type
            == tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
            and (not estimating_kv_cache
                 or _has_variable_kv_cache_geometry(_model_config))):
        derived_windows = _derive_v2_layer_type_attention_windows(
            kv_cache_config, kv_cache_manager_cls, _model_config, max_seq_len)
    if derived_windows is not None:
        if layer_mask is None and spec_config is not None:
            # `get_pp_layers` appends the one-model speculative layers after
            # the decoder layers when they share this manager, and V2 resolves
            # each layer's window by global layer id: give them the full
            # context the single-window default gave them instead of wrapping
            # them onto the decoder pattern.
            derived_windows = derived_windows + [int(
                max_seq_len)] * get_num_spec_layers(spec_config)
        assert uses_vswa_kv_cache_layout(derived_windows), (
            "derived per-layer windows must select a VSWA layout; a non-VSWA "
            "vector would reshape the single pool instead of splitting it")
        logger.info(
            "Derived per-layer max_attention_window from layer_types for "
            f"{kv_cache_manager_cls.__name__}: {derived_windows} "
            f"({len(set(derived_windows))} distinct windows)")
        kv_cache_config = copy.copy(kv_cache_config)
        kv_cache_config.max_attention_window = derived_windows

    kv_cache_dtype = _kv_cache_dtype(quant_config, dtype)

    # Use provided num_layers if available, otherwise use config.
    # When layer_mask is set (e.g., KV sharing), num_layers for the cache
    # manager must equal the number of enabled (True) layers in the mask.
    if num_layers is not None:
        num_hidden_layers = num_layers
    elif layer_mask is not None:
        num_hidden_layers = sum(layer_mask)
    else:
        num_hidden_layers = config.num_hidden_layers
    # Only include draft KV heads in the per-layer list when draft layers
    # are NOT handled by a separate draft KV cache manager.  When layer_mask
    # is provided from the caller, it means the main KV cache covers only
    # the masked (target) layers and draft layers live in their own manager.
    draft_config_for_kv = None
    if layer_mask is None:
        draft_config_for_kv = (getattr(model_engine.model, 'draft_config', None)
                               if model_engine is not None else None)
    # Use model-provided per-layer KV heads directly; otherwise expand the
    # scalar value for speculative decoding when needed.
    if isinstance(num_key_value_heads, list):
        per_layer_num_kv_heads = num_key_value_heads
    else:
        per_layer_num_kv_heads = _build_per_layer_num_kv_heads(
            num_key_value_heads, num_hidden_layers, spec_config,
            draft_config_for_kv)
    manager_extra_kwargs = {}
    if issubclass(kv_cache_manager_cls, KVCacheManagerV2):
        # Every V2 manager gets it once, in each branch; V1 managers do not read it.
        manager_extra_kwargs["is_disagg"] = is_disagg
        manager_extra_kwargs[
            "enable_locality_domains"] = enable_locality_domains
        manager_extra_kwargs["max_cuda_graph_batch_size"] = (
            model_engine.max_cuda_graph_batch_size
            if model_engine is not None else max_cuda_graph_batch_size)
        manager_extra_kwargs["enable_cuda_graph"] = enable_cuda_graph
        manager_extra_kwargs[
            "gen_preemption_headroom"] = gen_preemption_headroom
        manager_extra_kwargs["enable_stats"] = enable_kv_cache_stats
        manager_extra_kwargs["max_copy_beam_width"] = max_copy_beam_width
        manager_extra_kwargs[
            "cold_page_codec_provider"] = cold_page_codec_provider
        if getattr(spec_config, "enable_confidence_scheduling", False):
            manager_extra_kwargs["num_reserved_index_slots"] = (
                _get_num_reserved_index_slots(spec_config, estimating_kv_cache))
        manager_extra_kwargs["kv_events_config"] = kv_events_config
        manager_extra_kwargs["joint_kv_cache_reuse"] = joint_kv_cache_reuse
        manager_extra_kwargs[
            "disable_overlap_scheduler"] = disable_overlap_scheduler
        manager_extra_kwargs["layer_specs"] = layer_specs
        manager_extra_kwargs[
            "shared_draft_block_width"] = shared_draft_block_width
        manager_extra_kwargs["remote_donor"] = remote_donor
        manager_extra_kwargs[
            "gen_completion_reservation"] = gen_completion_reservation
        manager_extra_kwargs["guaranteed_no_evict"] = guaranteed_no_evict
        if numa_local_pinned_buffers:
            manager_extra_kwargs["numa_local_pinned_buffers"] = True
        manager_extra_kwargs.update(draft_cache_kwargs)
        # Vocab size also enables multimodal event decoding and its per-block
        # digest scan. Leave it unset for text-only engines. Without an engine
        # (e.g. separate one-model draft caches), preserve config resolution:
        # a text sub-config alone cannot identify a multimodal deployment.
        needs_multimodal_keys = model_engine is None or is_multimodal(
            model_engine.model, model_engine.input_processor)
        manager_extra_kwargs["vocab_size"] = (resolve_vocab_size(config) if
                                              needs_multimodal_keys else None)
        if (needs_multimodal_keys and manager_extra_kwargs["vocab_size"] is None
                and kv_cache_config.enable_block_reuse):
            logger.warning(
                "Could not resolve vocab_size from the model config; "
                "multimodal requests will fail when block reuse is on. "
                "Disable block reuse to serve them.")
    elif kv_events_config is not None and kv_events_config.enable_kv_cache_events:
        logger.warning(
            "kv_cache_config.kv_events_config is set but streaming KV event "
            "publishing requires KV cache manager V2; events will not be "
            f"published for {kv_cache_manager_cls.__name__}.")

    recurrent_state_spec = get_model_config_recurrent_state_spec(_model_config)
    if recurrent_state_spec is not None:
        # One construction for every recurrent family. It precedes the
        # is_mla(...) route: the Kimi K3 and GLM5-next configs carry MLA
        # fields, but only some of their layers are MLA.
        _validate_recurrent_manager_cls(kv_cache_manager_cls,
                                        recurrent_state_spec, config)
        if max_beam_width > 1:
            raise ValueError(
                "MambaHybridCacheManager + beam search is not supported yet.")
        model = model_engine.model if model_engine is not None else None
        get_replay_options = None
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            if not issubclass(kv_cache_manager_cls, MambaHybridCacheManagerV2):
                raise ValueError(
                    "KDA 2FP4 replay requires KV cache manager V2.")
            get_replay_options = _require_kda_2fp4_support(kv_cache_manager_cls)
        # V2 family managers take a resolved MambaStateLayout and derive their
        # own attention geometry and options in __init__ from model_config,
        # model and sparse_attention_config; V1 hybrid managers resolve them in
        # legacy.py.
        if issubclass(kv_cache_manager_cls, MambaHybridCacheManagerV2):
            use_separate_draft_kv_cache = (
                not mapping.enable_attention_dp
                and should_use_separate_draft_kv_cache(spec_config))
            mamba_layer_mask, full_attention_layer_mask = (
                resolve_mamba_layer_masks(
                    recurrent_state_spec,
                    spec_config=spec_config,
                    is_draft=is_draft,
                    use_separate_draft_kv_cache=use_separate_draft_kv_cache,
                ))
            num_appended_attention_layers = (
                len(layer_specs) if layer_specs
                and kv_cache_manager_cls.accepts_appended_draft_layers() else 0)
            state_layout = resolve_mamba_state_layout(
                recurrent_state_spec,
                mapping,
                mamba_layer_mask=mamba_layer_mask,
                full_attention_layer_mask=full_attention_layer_mask,
                max_batch_size=max_batch_size,
                spec_config=spec_config,
                num_reserved_index_slots=manager_extra_kwargs.get(
                    "num_reserved_index_slots", 0),
                is_disagg=is_disagg,
                num_appended_attention_layers=num_appended_attention_layers,
            )
            if get_replay_options is not None:
                manager_extra_kwargs.update(
                    get_replay_options(_model_config, model, spec_config,
                                       state_layout))
            kv_cache_manager = construct_manager(
                state_layout=state_layout,
                kv_cache_config=kv_cache_config,
                kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
                CacheType.SELF,
                layer_mask=full_attention_layer_mask,
                num_kv_heads=per_layer_num_kv_heads,
                head_dim=head_dim,
                tokens_per_block=tokens_per_block,
                max_seq_len=max_seq_len,
                max_num_tokens=max_num_tokens,
                is_draft=is_draft,
                max_batch_size=max_batch_size,
                mapping=mapping,
                dtype=kv_cache_dtype,
                spec_config=spec_config,
                is_estimating_kv_cache=estimating_kv_cache,
                execution_stream=execution_stream,
                model_config=_model_config,
                model=model,
                sparse_attention_config=sparse_attention_config,
                **manager_extra_kwargs,
            )
        else:
            mamba_params = extract_mamba_kv_cache_params(
                _model_config, spec_config=spec_config)
            mamba_layer_mask, full_attention_layer_mask = (
                _get_mamba_cache_layer_masks(
                    mamba_params,
                    mapping,
                    spec_config,
                    is_draft,
                ))
            from .kv_cache.mamba_cache_manager.legacy import \
                legacy_recurrent_manager_arguments
            (attention_cache_type, attention_num_kv_heads, attention_head_dim,
             family_kwargs) = legacy_recurrent_manager_arguments(
                 kv_cache_manager_cls,
                 config,
                 quant_config,
                 mamba_params,
                 model,
                 num_kv_heads=per_layer_num_kv_heads,
                 head_dim=head_dim)
            num_mamba_layers = (0 if is_draft
                                and mamba_params.num_draft_layers > 0 else
                                mamba_params.num_mamba_layers)
            kv_cache_manager = construct_manager(
                # recurrent-state parameters
                mamba_d_state=mamba_params.state_size,
                mamba_d_conv=mamba_params.conv_kernel,
                mamba_num_heads=mamba_params.num_heads,
                mamba_n_groups=mamba_params.n_groups,
                mamba_head_dim=mamba_params.head_dim,
                mamba_num_layers=num_mamba_layers,
                mamba_layer_mask=mamba_layer_mask,
                mamba_cache_dtype=mamba_params.dtype,
                mamba_ssm_cache_dtype=mamba_params.mamba_ssm_cache_dtype,
                # kv cache parameters
                kv_cache_config=kv_cache_config,
                kv_cache_type=attention_cache_type,
                num_layers=sum(full_attention_layer_mask),
                layer_mask=full_attention_layer_mask,
                num_kv_heads=attention_num_kv_heads,
                head_dim=attention_head_dim,
                tokens_per_block=tokens_per_block,
                max_seq_len=max_seq_len,
                max_num_tokens=max_num_tokens,
                is_draft=is_draft,
                max_batch_size=max_batch_size,
                mapping=mapping,
                dtype=kv_cache_dtype,
                spec_config=spec_config,
                is_estimating_kv_cache=estimating_kv_cache,
                execution_stream=execution_stream,
                **family_kwargs,
                **manager_extra_kwargs,
            )
    elif (getattr(sparse_attention_config, "algorithm", None) == "csa2"
          or is_mla(config)):
        if getattr(sparse_attention_config, "algorithm", None) == "csa2":
            from ..attention.backends.sparse import params as sparse_params
            manager_extra_kwargs["indexer_logits_budget"] = (
                sparse_params.csa2_indexer_logits_budget(_model_config))
            manager_extra_kwargs["context_swa_layer_limit"] = (
                _model_config.extra_attrs.get("csa2_context_swa_layer_limit"))
            manager_extra_kwargs["encoder_replay"] = (
                _model_config.extra_attrs.get("csa2_encoder_replay"))
            manager_extra_kwargs["bounded_replay_on_generation"] = (
                _model_config.extra_attrs.get("bounded_replay_on_generation",
                                              False))
        elif (getattr(sparse_attention_config, "algorithm", None) == "dsa"
              and issubclass(kv_cache_manager_cls, KVCacheManagerV2)):
            manager_extra_kwargs[
                "modeling_v2_target"] = _model_config.modeling_v2_target
        kv_cache_manager = construct_manager(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
            num_layers=num_hidden_layers,
            num_kv_heads=1,
            head_dim=(getattr(config, "head_dim", 512)
                      if sparse_attention_config is not None
                      and sparse_attention_config.algorithm == "csa2" else
                      config.kv_lora_rank + config.qk_rope_head_dim),
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
            spec_config=spec_config,
            max_num_tokens=max_num_tokens,
            max_beam_width=max_beam_width,
            is_draft=is_draft,
            kv_connector_manager=kv_connector_manager
            if not estimating_kv_cache else None,
            sparse_attention_config=sparse_attention_config,
            pretrained_config=config,
            is_estimating_kv_cache=estimating_kv_cache,
            execution_stream=execution_stream,
            layer_mask=layer_mask,
            **manager_extra_kwargs,
        )
    else:
        # NOTE: this is a workaround for VSWA to switch to calculate_max_num_blocks_for_vswa in KVCahceManager
        # Only needed for V1; V2 handles per-layer windows natively via life cycles.
        is_vswa = uses_vswa_kv_cache_layout(
            kv_cache_config.max_attention_window)
        binding_model_config = None
        if is_vswa and kv_cache_manager_cls.__name__ == "KVCacheManager":
            binding_model_config = _model_config.get_bindings_model_config(
                tokens_per_block=tokens_per_block,
                kv_cache_config=kv_cache_config,
                spec_config=spec_config)

        # KVCacheManager (V1) doesn't support per-layer head_dim lists;
        # use max for estimation. KVCacheManagerV2 handles lists natively.
        effective_head_dim = (
            max(head_dim) if isinstance(head_dim, list)
            and kv_cache_manager_cls.__name__ == "KVCacheManager" else head_dim)
        kv_cache_manager = construct_manager(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_hidden_layers,
            num_kv_heads=per_layer_num_kv_heads,
            head_dim=effective_head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
            spec_config=spec_config,
            max_num_tokens=max_num_tokens,
            model_config=binding_model_config,
            max_beam_width=max_beam_width,
            is_draft=is_draft,
            kv_connector_manager=kv_connector_manager
            if not estimating_kv_cache else None,
            sparse_attention_config=sparse_attention_config,
            pretrained_config=config,
            is_estimating_kv_cache=estimating_kv_cache,
            execution_stream=execution_stream,
            layer_mask=layer_mask,
            **manager_extra_kwargs,
        )
    # Propagate the finalized chunked-prefill flag so KVCacheManager.fit_token_budget
    # only shrinks context chunks when the attention backend can consume a
    # partial context chunk. The flag is read from attn_runtime_features, which
    # py_executor_creator finalizes (including the SM-version /
    # attention-backend overrides) before build_managers runs.
    if isinstance(kv_cache_manager,
                  KVCacheManager) and model_engine is not None:
        kv_cache_manager.enable_chunked_prefill = bool(
            model_engine.attn_runtime_features.chunked_prefill)

    return kv_cache_manager


def _is_cold_page_config(
    config: KvCacheCompressionConfig
) -> TypeGuard[ColdPageQuantizationCompressionConfig]:
    return config.algorithm == "quantization_for_cold_page"


def validate_kv_cache_compression_compatibility(
    config: KvCacheCompressionConfig,
    kv_cache_config: KvCacheConfig,
    spec_config: Optional[SpeculativeConfig],
) -> None:
    """Reject unsupported KV-cache compression feature combinations."""
    if _is_cold_page_config(config):
        if config.quant == "nvfp4" and not is_sm_100f():
            raise UnsupportedError(
                "NVFP4 cold-page quantization requires an SM100-family device "
                "(SM100, SM103 or SM107).")
        if config.quant == "turboquant" and get_sm_version() < 80:
            raise UnsupportedError(
                "TurboQuant cold-page quantization requires a device with "
                "compute capability 8.0 or newer: its Triton kernels use "
                "tensor-core tl.dot.")
    elif config.algorithm == "triattention" and not is_sm_100f():
        raise UnsupportedError(
            "TriAttention requires an SM100-family device (SM100 or SM103).")

    if kv_cache_config.enable_block_reuse and not config.supports_block_reuse():
        raise ValueError(
            f"KV-cache compression algorithm {config.algorithm!r} does not "
            "support KV-cache block reuse. Set "
            "KvCacheConfig.enable_block_reuse=False.")
    if spec_config is None:
        return
    if not config.supports_speculative_decoding():
        guidance = ("; TriAttention requires eviction_mode='union'"
                    if config.algorithm == "triattention" else "")
        raise ValueError(
            f"KV-cache compression algorithm {config.algorithm!r} does not "
            "support speculative decoding with its current configuration"
            f"{guidance}")
    mode = spec_config.spec_dec_mode
    if _is_cold_page_config(config):
        supported = mode.is_mtp_eagle_one_model() or mode.is_eagle3_one_model()
        guidance = "one-model MTP-EAGLE or EAGLE3"
    else:
        from ..kv_cache_compression.triattention.triattention import \
            TriAttentionCompressionManager

        supported = mode in TriAttentionCompressionManager.speculative_modes_for(
            config)
        guidance = "one-model MTP or EAGLE3"
    if not supported:
        raise ValueError(
            f"KV-cache compression does not support speculative decoding "
            f"mode {mode.name}; use {guidance}")


def _validate_fractional_turboquant_kv_layout(bits: float,
                                              model_config: ModelConfig,
                                              active_kv_is_fp8: bool) -> None:
    """Reject fractional TurboQuant bits for a token-major main K/V cache.

    Fractional bits choose a channel split per KV head and code each head's
    rows of a Page together, so they need head-major Pages
    ([heads, tokens, dim]).
    """
    layout = None
    if model_config.attn_backend.upper() == "VANILLA":
        layout = "attn_backend='VANILLA'"
    sparse = model_config.sparse_attention_config
    if getattr(sparse, "algorithm", None) == "minimax_m3":
        from ..attention.backends.sparse.minimax_m3 import \
            MiniMaxM3KVCacheManagerV2
        dtype = tensorrt_llm.bindings.DataType.FP8 if active_kv_is_fp8 else None
        if not MiniMaxM3KVCacheManagerV2.main_kv_is_head_major(sparse, dtype):
            layout = ("MiniMax-M3 sparse attention with the triton "
                      "implementation and an FP8 KV cache")
    if layout is not None:
        raise ValueError(
            f"turboquant_bits={bits:g} needs a head-major KV "
            f"cache, but {layout} stores K and V token-major. Set "
            "kv_cache_compression_config.turboquant_bits to 2, 3, or 4.")


def create_kv_cache_compression_manager(
    config: Optional[KvCacheCompressionConfig],
    *,
    model_engine: ModelEngine,
    kv_cache_config: KvCacheConfig,
    is_disagg: bool = False,
    has_independent_draft_kv_cache: bool = False,
) -> Optional[KVCacheCompressionManager]:
    """Validate, select, and construct the configured manager before KVCM."""
    if config is None:
        return None
    if model_engine.mapping.has_cp_helix():
        # TODO: Revisit after KVCC validates HELIX-sharded Page ownership and migration.
        raise ValueError(
            "KV-cache compression does not support HELIX context parallelism.")

    if _is_cold_page_config(config):
        if config.quant not in ("nvfp4", "turboquant"):
            raise NotImplementedError(
                f"Unsupported cold-page quantization format {config.quant!r}")
        quant_config = model_engine.model.model_config.quant_config
        active_kv_is_nvfp4 = (quant_config is not None and getattr(
            quant_config, "kv_cache_quant_algo", None) == QuantAlgo.NVFP4)
        if config.quant == "turboquant":
            if active_kv_is_nvfp4:
                raise ValueError(
                    "TurboQuant cold pages decode to an FP16, BF16, or FP8 "
                    "active KV cache, but the active KV cache uses NVFP4. Use "
                    "an FP16, BF16, or FP8 KV cache, or remove "
                    "kv_cache_compression_config.")
            validate_kv_cache_compression_compatibility(
                config, kv_cache_config, model_engine.spec_config)
            active_kv_is_fp8 = getattr(
                kv_cache_config, "dtype",
                "auto") == "fp8" or (quant_config is not None and getattr(
                    quant_config, "kv_cache_quant_algo", None) == QuantAlgo.FP8)
            if active_kv_is_fp8 and get_sm_version() < 89:
                # Triton's FP8 (e4m3) loads and stores need SM89.
                raise UnsupportedError(
                    "TurboQuant cold pages of an FP8 KV cache require a device "
                    "with compute capability 8.9 or newer; use an FP16 or BF16 "
                    "KV cache on this device.")
            model_config = model_engine.model.model_config
            if (isinstance(config, ColdPageQuantizationCompressionConfig)
                    and config.turboquant_bits % 1):
                _validate_fractional_turboquant_kv_layout(
                    config.turboquant_bits, model_config, active_kv_is_fp8)
            # The TurboQuant codec imports Triton; keep executor startup lazy.
            from ..kv_cache_compression.quantization_for_cold_page.turboquant_quantization import \
                TurboQuantColdPageQuantizationCompression

            return TurboQuantColdPageQuantizationCompression(
                config, pretrained_config=model_config.pretrained_config)
        if active_kv_is_nvfp4:
            logger.info(
                "Skipping cold-page NVFP4 quantization because the active KV "
                "cache already uses NVFP4; KVCM will migrate it losslessly.")
            return None

        validate_kv_cache_compression_compatibility(config, kv_cache_config,
                                                    model_engine.spec_config)
        from ..kv_cache_compression.quantization_for_cold_page.nvfp4_quantization import \
            Nvfp4ColdPageQuantizationCompression

        return Nvfp4ColdPageQuantizationCompression(
            config,
            pretrained_config=model_engine.model.model_config.pretrained_config,
        )

    if config.algorithm == "triattention":
        validate_kv_cache_compression_compatibility(config, kv_cache_config,
                                                    model_engine.spec_config)
        # TriAttention imports CuTe/CUTLASS; keep normal executor startup lazy.
        from ..kv_cache_compression.triattention.triattention import \
            TriAttentionCompressionManager

        TriAttentionCompressionManager.capabilities.validate(
            model_engine.mapping,
            is_disagg=is_disagg,
            has_independent_draft_kv_cache=has_independent_draft_kv_cache)
        spec = model_engine.spec_config
        return TriAttentionCompressionManager(
            config,
            pretrained_config=model_engine.model.model_config.pretrained_config,
            model=model_engine.model,
            mapping=model_engine.mapping,
            has_appended_mtp=(spec is not None
                              and not has_independent_draft_kv_cache
                              and spec.spec_dec_mode.is_mtp_one_model()
                              and get_num_spec_layers(spec) > 0),
        )

    logger.warning(
        "KV-cache compression algorithm '%s' is not registered; running without "
        "a compression manager.",
        config.algorithm,
    )
    return None


def compute_max_num_sequences(mapping: Mapping,
                              max_batch_size: int,
                              disable_overlap_scheduler: bool,
                              enable_overlap_headroom: bool = False,
                              gen_preemption_headroom: int = 0) -> int:
    """Size the sequence-slot pool (and the sampler state it indexes).

    ``enable_overlap_headroom`` is intentionally opt-in; see
    ``should_enable_overlap_headroom``. Pipeline parallelism already sizes the
    pool by ``pp_size``. GEN slot preemption adds a slot per paused request.
    """
    if mapping.has_pp():
        num_micro_batches = mapping.pp_size
    else:
        num_micro_batches = (2 if enable_overlap_headroom
                             and not disable_overlap_scheduler else 1)
    return max_batch_size * num_micro_batches + gen_preemption_headroom


def resolve_max_num_sequences(model_engine,
                              mapping: Mapping,
                              max_batch_size: int,
                              llm_args,
                              max_num_sequences: Optional[int] = None) -> int:
    """Resolve the seat-pool size, preferring an explicit value, then the
    engine's published pool, then a fresh ``compute_max_num_sequences``."""
    if max_num_sequences is not None:
        return max_num_sequences
    engine_seats = getattr(model_engine, "max_num_seq_slots", None)
    if engine_seats is not None:
        return engine_seats
    return compute_max_num_sequences(
        mapping,
        max_batch_size,
        llm_args.disable_overlap_scheduler,
        enable_overlap_headroom=getattr(model_engine, "enable_overlap_headroom",
                                        False),
        gen_preemption_headroom=headroom_for_args(max_batch_size, llm_args))


def should_enable_adp_dummy_fixes(mapping: Mapping) -> bool:
    """Enable transactional ADP dummy handling while PP remains follow-up."""
    return not mapping.has_pp()


_VALIDATED_OVERLAP_ADP_DUMMY_MODEL_TYPES = ("deepseek_v4", "qwen3_5_moe")


def should_enable_scheduler_aware_adp_dummy(
        model_type: Optional[str], mapping: Mapping,
        disable_overlap_scheduler: bool) -> bool:
    """Enable scheduler-aware padding for validated lifecycle configurations."""
    return (should_enable_adp_dummy_fixes(mapping)
            and (disable_overlap_scheduler
                 or model_type in _VALIDATED_OVERLAP_ADP_DUMMY_MODEL_TYPES))


def should_enable_non_overlap_adp_forward_intent(
        mapping: Mapping, disable_overlap_scheduler: bool) -> bool:
    """Enable fresh cross-rank dummy intent for the generic non-overlap path."""
    return (should_enable_adp_dummy_fixes(mapping)
            and disable_overlap_scheduler)


def should_enable_overlap_headroom(mapping: Mapping,
                                   disable_overlap_scheduler: bool,
                                   kv_cache_manager_is_v2: bool,
                                   is_hybrid: bool = False) -> bool:
    """Gate the extra micro-batch of sequence slots.

    True only where a retiring request and the replacement that took its place
    can own a seat at the same time: non-PP, overlap-on, V2 and non-hybrid.

    Under the overlap scheduler a request that emitted its last token keeps its
    seat until the next iteration's ``_process_previous_batch``, which runs
    after that iteration has already admitted new work. Admission excludes such
    retiring requests whenever this gate is on (``ADPRouter`` on the
    attention-DP path, ``_fetch_new_requests`` otherwise, except aggregated
    requests), so the replacement cohort needs seats of its own. Without the
    extra micro-batch, a workload whose requests retire after one iteration --
    a context server, where every request finishes in its prefill step -- can
    only refill the seats the previous iteration did not use, and runs at
    roughly half its batch.

    Every pool indexed by ``py_seq_slot`` must cover the real slots returned by
    ``compute_max_num_sequences`` when overlap headroom is enabled.
    Hybrid recurrent state pools can hold the active batch and its paused GEN
    residents, but have no reserve for an additional retiring batch.
    """
    if is_hybrid or not kv_cache_manager_is_v2:
        return False
    return not mapping.has_pp() and not disable_overlap_scheduler


def validate_seq_slot_pool_covers_admission(max_num_sequences: int,
                                            kv_cache_manager) -> None:
    """Fail at startup if the KV index pool cannot cover the seat pool.

    The check is one-sided on purpose: an index pool narrower than the seat pool
    silently defers admitted requests, while a wider one is legitimate. Managers
    that do not publish an integer ``max_admissible_sequences`` are skipped.
    """
    admissible = getattr(kv_cache_manager, "max_admissible_sequences", None)
    if not isinstance(admissible, int):
        return
    if admissible >= max_num_sequences:
        return
    raise ValueError(
        f"{type(kv_cache_manager).__name__} can lease KV cache indices for "
        f"{admissible} concurrent sequences but the executor's sequence-slot "
        f"pool holds {max_num_sequences}: the index pool is smaller than the "
        "seat pool, so admitted requests would be silently deferred one at a "
        "time (nvbug 6627795). The seat pool must come from "
        "_util.compute_max_num_sequences and the index pool must cover it; a "
        "shortfall means one of them was re-derived from max_batch_size.")


def create_py_executor_resources(
    *,
    dist,
    resources,
    mapping,
    llm_args,
    ctx_chunk_config,
    model_engine,
    lora_config: Optional[LoraConfig] = None,
    kv_connector_manager: Optional[KvCacheConnectorManager] = None,
    max_seq_len: Optional[int] = None,
    max_batch_size: Optional[int] = None,
    max_beam_width: Optional[int] = None,
    max_num_tokens: Optional[int] = None,
    peft_cache_config: Optional[PeftCacheConfig] = None,
    scheduler_config: Optional[SchedulerConfig] = None,
    cache_transceiver_config: Optional[CacheTransceiverConfig] = None,
    virtual_memory_pools: Optional[dict] = None,
    execution_stream: Optional[torch.cuda.Stream] = None,
    dwdp_manager: Optional[DwdpManager] = None,
    dense_dwdp_manager: Optional[DenseDwdpManager] = None,
    max_num_sequences: Optional[int] = None,
) -> PyExecutorResources:
    """Build the resource graph shared by initial execution and rebinding."""
    # Reject a live phase before changing global dispatch state, mutating the
    # resource bundle or allocating LoRA state.
    seq_slot_manager = resources.get(ResourceManagerType.SEQ_SLOT_MANAGER)
    if seq_slot_manager is not None and seq_slot_manager.slot_manager.slot_mapping:
        raise RuntimeError(
            "Sequence slots must be released before resource rebinding")

    set_low_latency_dispatch(
        getattr(llm_args, 'enable_low_latency_host_dispatch', False))

    kv_cache_manager = resources.get(ResourceManagerType.KV_CACHE_MANAGER, None)

    is_disagg = is_disagg_enabled(cache_transceiver_config)

    max_num_sequences = resolve_max_num_sequences(
        model_engine,
        mapping,
        max_batch_size,
        llm_args,
        max_num_sequences=max_num_sequences)

    logger.info(
        f"max_seq_len={max_seq_len}, max_num_requests={max_num_sequences}, max_num_tokens={max_num_tokens}, max_batch_size={max_batch_size}"
    )
    for key, value in llm_args.extra_resource_managers.items():
        if key in resources:
            raise ValueError(
                f"Cannot overwrite existing resource manager {key}.")
        resources[key] = value

    peft_cache_manager = None
    if lora_config is not None:
        lora_owner = model_engine.initialize_lora_owner()
        # Meta initialization copies the model config; PEFT must configure the executor's copy.
        lora_owner.configure_hf_targets(lora_config)
        # TODO: Refactor dimension resolution into a LoraModuleDimensions
        # dataclass to avoid ad-hoc getattr + TP-division blocks per model type.
        from tensorrt_llm.bindings import LoraModule

        initial_lora_data_type = None
        if len(lora_config.lora_dir) == 1:
            # Route to appropriate loader based on checkpoint source
            initial_lora_data_type = _get_initial_lora_data_type(
                load_torch_lora(lora_config, owner=lora_owner))
        else:
            assert len(lora_config.lora_target_modules
                       ) >= 1, "Expecting at least one lora target module"
            if not bool(lora_config.trtllm_modules_to_hf_modules):
                lora_config.trtllm_modules_to_hf_modules = get_default_trtllm_modules_to_hf_modules(
                )

        model_binding_config = model_engine.model.model_config.get_bindings_model_config(
            is_disagg=is_disagg)

        num_experts = _try_infer_num_experts(model_engine.model.model_config)

        num_kv_attention_heads_per_layer = model_binding_config.num_kv_heads_per_layer
        if max(num_kv_attention_heads_per_layer) != min(
                num_kv_attention_heads_per_layer):
            logger.warning(
                "Defining LORA with per-layer KV heads is not supported for LORA, using the max number of KV heads per layer"
            )
            num_kv_attention_heads = max(num_kv_attention_heads_per_layer)
        else:
            # all layers have the same number of KV heads
            num_kv_attention_heads = num_kv_attention_heads_per_layer[0]

        pretrained_config = model_engine.model.model_config.pretrained_config

        # Derive shared expert intermediate size from the LoRA adapter
        # weights, which are the source of truth for dimension validation.
        # The model config's shared_expert_intermediate_size may not match
        # the adapter (e.g., upcycled models).
        shared_expert_hidden_size = 0
        if lora_config.lora_dir:
            shared_expert_global = _infer_shared_expert_size_from_adapter(
                lora_config.lora_dir[0])
            if shared_expert_global > 0:
                shared_expert_hidden_size = shared_expert_global // mapping.tp_size

        moe_hidden_size = 0
        moe_intermediate = getattr(pretrained_config, 'moe_intermediate_size',
                                   None)
        if moe_intermediate is not None and moe_intermediate > 0:
            moe_hidden_size = moe_intermediate // mapping.tp_size

        mamba_in_proj_size = 0
        mamba_inner_size = 0
        mamba_lora_dims = resolve_mamba_lora_projection_dims(
            pretrained_config, model_cls=model_class_of(model_engine.model))
        if mamba_lora_dims is not None:
            d_in_proj, d_inner = mamba_lora_dims
            mamba_in_proj_size = d_in_proj // mapping.tp_size
            mamba_inner_size = d_inner // mapping.tp_size

        # MoE latent size for latent MoE models (e.g., Nemotron-H SuperV3).
        # Latent projections are replicated (not TP-sharded), so pass the
        # raw config value without dividing by tp_size.
        moe_latent_size = getattr(pretrained_config, 'moe_latent_size', 0) or 0

        # For MoE models with shared experts: replace mlp_* target modules with
        # shared_expert_* equivalents. The shared expert uses different LoRA
        # module types with their own intermediate size. For pure MoE models
        # (no dense MLP layers), mlp_* modules don't exist in the model.
        target_modules = list(lora_config.lora_target_modules)
        if shared_expert_hidden_size > 0:
            has_dense_mlp = bool(
                getattr(pretrained_config, 'mlp_only_layers', None))
            mlp_to_shared_expert = {
                'mlp_h_to_4h': 'shared_expert_h_to_4h',
                'mlp_4h_to_h': 'shared_expert_4h_to_h',
                'mlp_gate': 'shared_expert_gate',
            }
            for mlp_mod, se_mod in mlp_to_shared_expert.items():
                if mlp_mod in target_modules:
                    if se_mod not in target_modules:
                        target_modules.append(se_mod)
                    if not has_dense_mlp:
                        target_modules.remove(mlp_mod)

        lora_modules = LoraModule.create_lora_modules(
            lora_module_names=target_modules,
            hidden_size=model_binding_config.hidden_size,
            mlp_hidden_size=model_binding_config.mlp_hidden_size,
            num_attention_heads=model_binding_config.num_heads,
            num_kv_attention_heads=num_kv_attention_heads,
            attention_head_size=model_binding_config.head_size,
            tp_size=mapping.tp_size,
            num_experts=num_experts,
            shared_expert_hidden_size=shared_expert_hidden_size,
            moe_hidden_size=moe_hidden_size,
            mamba_in_proj_size=mamba_in_proj_size,
            mamba_inner_size=mamba_inner_size,
            moe_latent_size=moe_latent_size)

        model_binding_config.use_lora_plugin = True
        model_binding_config.lora_modules = lora_modules
        model_binding_config.max_lora_rank = lora_config.max_lora_rank

        max_lora_rank = lora_config.max_lora_rank
        num_lora_modules = _compute_num_lora_modules(
            pretrained_config,
            target_modules + lora_config.missing_qkv_modules,
        )

        peft_cache_config_model = PeftCacheConfig(
        ) if peft_cache_config is None else peft_cache_config
        if lora_config.max_loras is not None:
            peft_cache_config_model.num_device_module_layer = \
                max_lora_rank * num_lora_modules * lora_config.max_loras
        if lora_config.max_cpu_loras is not None:
            peft_cache_config_model.num_host_module_layer = \
                max_lora_rank * num_lora_modules * lora_config.max_cpu_loras

        from tensorrt_llm.bindings import WorldConfig
        world_config = WorldConfig(
            tensor_parallelism=mapping.tp_size,
            pipeline_parallelism=mapping.pp_size,
            context_parallelism=mapping.cp_size,
            rank=dist.mapping.rank,
            gpus_per_node=dist.mapping.gpus_per_node,
        )
        lora_model_config = make_lora_model_config(
            model_engine.model,
            target_modules,
            lora_config.trtllm_modules_to_hf_modules,
            lora_config.swap_gate_up_proj_lora_b_weight,
            owner=lora_owner,
        )
        model_engine.set_lora_model_config(lora_model_config)
        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config_model,
            lora_config=lora_config,
            model_config=model_binding_config,
            lora_model_config=lora_model_config,
            world_config=world_config,
            execution_stream=execution_stream,
            initial_data_type=initial_lora_data_type,
        )
        resources[ResourceManagerType.PEFT_CACHE_MANAGER] = peft_cache_manager
        model_engine.init_cuda_graph_lora_manager(lora_config)

    validate_seq_slot_pool_covers_admission(max_num_sequences, kv_cache_manager)
    resources[ResourceManagerType.SEQ_SLOT_MANAGER] = SeqSlotManager(
        max_num_sequences)

    compression_manager = resources.get(
        ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
    if compression_manager is not None:
        from ..kv_cache_compression.runtime import bind_compression_manager
        bind_compression_manager(
            compression_manager, mapping, kv_cache_manager,
            resources.get(ResourceManagerType.DRAFT_KV_CACHE_MANAGER))
    resource_manager = ResourceManager(resources)

    # KV cache manager runs last (others may depend on it), except the
    # compression manager which reconciles after it (below).
    if kv_cache_manager is not None:
        resource_manager.resource_managers.move_to_end(
            ResourceManagerType.KV_CACHE_MANAGER, last=True)
    cross_kv_cache_manager = resources.get(
        ResourceManagerType.CROSS_KV_CACHE_MANAGER)
    if cross_kv_cache_manager is not None:
        resource_manager.resource_managers.move_to_end(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER, last=True)
    # Iteration-driven compression is the final reconciler after every native
    # KV manager. Cold-page quantization runs only at native storage migration.
    if (ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
            in resource_manager.resource_managers):
        resource_manager.resource_managers.move_to_end(
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER, last=True)

    # When scheduler_capacity == 1, attention dp dummy request will prevent the scheduling of DISAGG_GENERATION_INIT.
    # Enlarge scheduler capacity to avoid DISAGG_GENERATION_INIT stuck in the scheduler.
    # V1 scheduler handles overlap via two_step_lookahead, so skip the
    # slot-pool overlap factor here.
    scheduler_capacity = max_batch_size * mapping.pp_size
    if scheduler_capacity == 1 and mapping.enable_attention_dp and kv_cache_manager:
        scheduler_capacity += 1

    # For encoder-decoder models, requests start in ENCODER_INIT and the
    # capacity scheduler must admit them already at that state so the
    # encoder loop can run. Decoder-only deployments keep the default
    # CONTEXT_INIT gating.
    no_schedule_until_state = (LlmRequestState.ENCODER_INIT
                               if cross_kv_cache_manager is not None else
                               LlmRequestState.CONTEXT_INIT)

    # V2 scheduler uses scheduler_capacity as the per-iteration request
    # budget (BudgetTracker.max_num_requests).  Unlike V1 which has a
    # separate CapacityScheduler (needs pp_size * max_batch_size to hold
    # requests across PP stages) and MicroBatchScheduler (uses
    # max_batch_size for per-forward batch limit), V2 merges both into
    # one loop.  PP on-the-fly is handled by inflight_request_ids
    # filtering, so its budget should be based on max_batch_size, not
    # max_num_sequences (which includes the pp_size multiplier).
    v2_scheduler_capacity = max_batch_size
    if v2_scheduler_capacity == 1 and mapping.enable_attention_dp and kv_cache_manager:
        v2_scheduler_capacity += 1

    context_scheduling_policy = (scheduler_config.context_scheduling_policy
                                 if scheduler_config is not None else
                                 ContextSchedulingPolicy.FCFS)
    if (not isinstance(kv_cache_manager, KVCacheManagerV2)
            and context_scheduling_policy != ContextSchedulingPolicy.FCFS):
        logger.warning(
            f"scheduler_config.context_scheduling_policy="
            f"{context_scheduling_policy.value} is ignored: it needs the KV "
            "cache manager V2 scheduler")
    if (not isinstance(kv_cache_manager, KVCacheManagerV2)
            and scheduler_config is not None
            and scheduler_config.max_gen_init_admissions_per_pass is not None):
        logger.warning(
            "scheduler_config.max_gen_init_admissions_per_pass is ignored: it "
            "needs the KV cache manager V2 scheduler")

    if (not isinstance(kv_cache_manager, KVCacheManagerV2)
            and scheduler_config is not None
            and scheduler_config.context_chunk_cap is not None):
        logger.warning(
            "scheduler_config.context_chunk_cap applies only to the KV cache "
            "manager V2 scheduler; it is ignored.")
    if (not isinstance(kv_cache_manager, KVCacheManagerV2)
            and scheduler_config is not None
            and (scheduler_config.context_demote_uncached_tokens is not None
                 or scheduler_config.context_demote_max_iters is not None)):
        logger.warning(
            "scheduler_config.context_demote_uncached_tokens and "
            "scheduler_config.context_demote_max_iters require the KV cache manager V2 scheduler."
        )
    if isinstance(kv_cache_manager, KVCacheManagerV2):
        # V2: interleaved scheduler handles both capacity and budget
        draft_kv_cache_manager = resources.get(
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
        model_hooks = runtime_hooks_of(model_engine.model)
        scheduler_policy = (scheduler_config.capacity_scheduler_policy
                            if scheduler_config is not None else
                            CapacitySchedulerPolicy.MAX_UTILIZATION)
        enable_prefix_aware_scheduling = (
            scheduler_config.enable_prefix_aware_scheduling
            if scheduler_config is not None else True)
        # Admission-time connector queries, or None when off. The executor
        # checks the connector, the overlap scheduler and attention DP once the
        # connector is bound.
        kv_connector_config = getattr(llm_args, "kv_connector_config", None)
        admission = (kv_connector_config.admission_query
                     if kv_connector_config is not None else None)
        ctx_cost_policy = model_hooks.context_chunk_cost_policy
        if ctx_cost_policy is not None and not (is_disagg and
                                                mapping.enable_attention_dp):
            logger.info(
                "Ignoring RuntimeHooks.context_chunk_cost_policy: requires "
                f"disaggregated attention-DP (is_disagg={is_disagg}, "
                f"enable_attention_dp={mapping.enable_attention_dp}).")
            ctx_cost_policy = None
        scheduler = KVCacheV2Scheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_cache_manager,
            scheduler_policy=scheduler_policy,
            ctx_chunk_config=ctx_chunk_config,
            peft_cache_manager=peft_cache_manager.impl
            if peft_cache_manager is not None else None,
            scheduler_capacity=v2_scheduler_capacity,
            draft_kv_cache_manager=draft_kv_cache_manager,
            cross_kv_cache_manager=cross_kv_cache_manager,
            no_schedule_until_state=no_schedule_until_state,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
            # A disaggregated generation worker must not replay context locally.
            enable_recompute_pause=not is_disagg,
            context_scheduling_policy=context_scheduling_policy,
            context_demote_uncached_tokens=(
                scheduler_config.context_demote_uncached_tokens
                if scheduler_config is not None else None),
            context_demote_max_iters=(scheduler_config.context_demote_max_iters
                                      if scheduler_config is not None else
                                      None),
            context_starvation_iterations=scheduler_config.
            context_starvation_iterations
            if scheduler_config is not None else None,
            # Ranks that schedule the same requests in lock step cannot recover
            # a remote cache level failure that only some of them saw.
            recover_lost_kv_per_rank=not (
                mapping.has_pp() or mapping.has_cp() or
                (mapping.has_tp() and mapping.tp_group_shares_requests)),
            max_gen_init_admissions_per_pass=(
                scheduler_config.max_gen_init_admissions_per_pass
                if scheduler_config is not None else None),
            exact_context_demotion=runtime_hooks_of(
                model_engine.model).exact_context_demotion,
            context_chunk_cost_policy=ctx_cost_policy,
            store_lease_touch=model_hooks.store_lease_touch,
            lend_prefix_wait_budget=model_hooks.lend_prefix_wait_budget,
            block_aligned_context_chunks=(
                model_hooks.block_aligned_context_chunks),
            enable_context_only_preemption=model_hooks.ctx_only_preemption,
            # Least-progress victims where context-only preemption applies
            # (a disaggregated context worker).
            preempt_least_prefill_progress=model_hooks.ctx_only_preemption
            and is_disagg,
            srpt_aging=model_hooks.ctx_srpt_aging,
            ctx_oop_retry_gate=model_hooks.ctx_oop_retry_gate,
            native_generation_admission=model_hooks.native_generation_admission,
            context_chunk_cap=(scheduler_config.context_chunk_cap
                               if scheduler_config is not None else None),
            # Non-ADP disaggregated context servers probe prefix reuse directly.
            context_demotion_probe=(is_disagg
                                    and _disagg_role(llm_args) == "context"
                                    and not mapping.enable_attention_dp),
            connector_admission=admission,
        )
    elif (scheduler_config is not None
          and scheduler_config.use_python_scheduler):
        enable_prefix_aware_scheduling = scheduler_config.enable_prefix_aware_scheduling
        scheduler = SimpleUnifiedScheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_cache_manager.impl
            if kv_cache_manager is not None else None,
            peft_cache_manager=peft_cache_manager.impl
            if peft_cache_manager is not None else None,
            scheduler_policy=scheduler_config.capacity_scheduler_policy,
            ctx_chunk_config=ctx_chunk_config,
            cross_kv_cache_manager=cross_kv_cache_manager.impl
            if cross_kv_cache_manager is not None else None,
            two_step_lookahead=mapping.has_pp(),
            scheduler_capacity=scheduler_capacity,
            no_schedule_until_state=no_schedule_until_state,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
        )
    else:
        enable_prefix_aware_scheduling = (
            scheduler_config.enable_prefix_aware_scheduling
            if scheduler_config is not None else True)
        capacity_scheduler = BindCapacityScheduler(
            scheduler_capacity,
            kv_cache_manager.impl if kv_cache_manager is not None else None,
            peft_cache_manager.impl if peft_cache_manager is not None else None,
            scheduler_config.capacity_scheduler_policy,
            cross_kv_cache_manager=cross_kv_cache_manager.impl
            if cross_kv_cache_manager is not None else None,
            two_step_lookahead=mapping.has_pp(),
            no_schedule_until_state=no_schedule_until_state,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
        )

        mb_scheduler = BindMicroBatchScheduler(
            max_batch_size,
            max_num_tokens,
            ctx_chunk_config,
            no_schedule_until_state=no_schedule_until_state,
        )

        reorder_policy_config = llm_args.reorder_policy_config
        if reorder_policy_config is not None:
            assert reorder_policy_config.policy_name == "AgentTree", "Reorder policy only supports AgentTree for now"
            capacity_scheduler.impl.set_agent_tree_reorder_policy(
                reorder_policy_config.policy_args.agent_percentage,
                reorder_policy_config.policy_args.agent_types,
                reorder_policy_config.policy_args.agent_inflight_seq_num)
        scheduler = SimpleScheduler(capacity_scheduler, mb_scheduler)

    if (model_engine.mm_encoder_item_scheduling_enabled
            and model_engine.mapping.is_first_pp_rank()):
        # Wrap the LLM scheduler with atomic MM item budgeting. ModelEngine
        # already validated model-capability-dependent feature combinations.
        multimodal_config = llm_args.multimodal_config
        # `mm_encoder_item_scheduling_enabled` already excludes the DISABLED
        # policy (a disabled model never reaches here and keeps the base LLM
        # scheduler), so only the EAGER vs DEFAULT variant is selected here.
        scheduler_cls = MultimodalScheduler
        if (multimodal_config.encoder_scheduling_policy ==
                MultimodalEncoderSchedulingPolicy.EAGER):
            logger.info("Eager multimodal encoder scheduling is enabled for "
                        "capacity-rejected active requests.")
            scheduler_cls = MultimodalEagerEncoderScheduler
        encoder_cache = model_engine.mm_encoder_cache
        if encoder_cache is None:
            raise RuntimeError(
                "MM encoder item scheduling requires its unified output cache")
        encoder_caps = model_engine.model.model_config.extra_attrs
        scheduler = scheduler_cls(
            scheduler,
            max_batch_size=encoder_caps["encoder_batch_size"],
            max_num_tokens=encoder_caps["encoder_max_num_tokens"],
            encoder_cache=encoder_cache,
            get_item_cache_keys=model_engine.get_mm_encoder_item_cache_keys,
            bytes_per_encoder_embedding=(
                model_engine.bytes_per_mm_encoder_embedding),
            retain_cache_entries=model_engine.model.encoder_cache_active,
            # V2 resolves actual KV reuse before encoder item selection.
            # V1 keeps whole-request encoder scheduling.
            context_chunk_unit_size=(
                ctx_chunk_config[1]
                if isinstance(kv_cache_manager, KVCacheManagerV2)
                and ctx_chunk_config is not None else None),
        )

    config = model_engine.model.model_config.pretrained_config
    attention_type = AttentionTypeCpp.MLA if is_mla(
        config) else AttentionTypeCpp.DEFAULT

    # For hybrid models, this has both impl and mamba_impl
    mamba_cache_manager = None
    if kv_cache_manager is not None and kv_cache_manager.keeps_recurrent_state:
        mamba_cache_manager = kv_cache_manager

    if is_disagg:
        # Transfer options the model opts into; both sides must apply them before
        # the transceiver exports its pools and creates its transfer agent.
        from ..disaggregation.native import fabric_writer
        from ..disaggregation.nixl import bounce_knobs
        transfer_hooks = runtime_hooks_of(model_engine.model)
        fabric_writer.set_model_default(transfer_hooks.kv_fabric_write)
        bounce_knobs.set_model_scatter_on_order_stream(
            transfer_hooks.bounce_scatter_on_order_stream)
    # Disaggregated serving's KV transfer buffers are allocated in C++ (C++ NIXL
    # bounce buffers also register their sizes directly with NixlBounceProvider);
    # the startup region names any remaining non-torch delta by measuring.
    with monitor_startup.region(monitor_names.REGION_KV_TRANSFER_BUFFERS,
                                per_executor=True):
        kv_cache_transceiver = create_kv_cache_transceiver(
            mapping, dist, kv_cache_manager, attention_type,
            cache_transceiver_config, mamba_cache_manager)

    waiting_queue_policy = (scheduler_config.waiting_queue_policy
                            if scheduler_config is not None else
                            WaitingQueuePolicy.FCFS)

    # For enc-dec models max_seq_len covers the (longer) encoder sequence, so
    # cap the executor's per-request max_tokens at the decoder position table
    # (max_target_positions).
    executor_max_seq_len = max_seq_len
    if model_engine.model.model_config.is_encoder_decoder:
        decoder_position_limit = getattr(config, "max_target_positions", None)
        if (decoder_position_limit is not None
                and executor_max_seq_len is not None):
            executor_max_seq_len = min(executor_max_seq_len,
                                       int(decoder_position_limit))

    return PyExecutorResources(
        resource_manager=resource_manager,
        scheduler=scheduler,
        kv_cache_transceiver=kv_cache_transceiver,
        peft_cache_config=peft_cache_config,
        virtual_memory_pools=virtual_memory_pools,
        kv_connector_manager=kv_connector_manager,
        dwdp_manager=dwdp_manager,
        dense_dwdp_manager=dense_dwdp_manager,
        max_seq_len=executor_max_seq_len,
        max_num_sequences=max_num_sequences,
        waiting_queue_policy=waiting_queue_policy,
    )


def create_py_executor_instance(
    *,
    dist,
    resources,
    mapping,
    llm_args,
    ctx_chunk_config,
    model_engine,
    start_worker,
    sampler,
    drafter,
    guided_decoder: Optional[GuidedDecoder] = None,
    capturable_guided_decoder: Optional[CapturableGuidedDecoder] = None,
    lora_config: Optional[LoraConfig] = None,
    garbage_collection_gen0_threshold: Optional[int] = None,
    kv_connector_manager: Optional[KvCacheConnectorManager] = None,
    resource_governor_queue=None,
    max_seq_len: Optional[int] = None,
    max_batch_size: Optional[int] = None,
    max_beam_width: Optional[int] = None,
    max_num_tokens: Optional[int] = None,
    peft_cache_config: Optional[PeftCacheConfig] = None,
    scheduler_config: Optional[SchedulerConfig] = None,
    cache_transceiver_config: Optional[CacheTransceiverConfig] = None,
    virtual_memory_pools: Optional[dict] = None,
    execution_stream: Optional[torch.cuda.Stream] = None,
    dwdp_manager: Optional[DwdpManager] = None,
    dense_dwdp_manager: Optional[DenseDwdpManager] = None,
    max_num_sequences: Optional[int] = None,
    transfer_budget_is_explicit: bool = False,
) -> PyExecutor:
    execution_resources = create_py_executor_resources(
        dist=dist,
        resources=resources,
        mapping=mapping,
        llm_args=llm_args,
        ctx_chunk_config=ctx_chunk_config,
        model_engine=model_engine,
        lora_config=lora_config,
        kv_connector_manager=kv_connector_manager,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        max_beam_width=max_beam_width,
        max_num_tokens=max_num_tokens,
        peft_cache_config=peft_cache_config,
        scheduler_config=scheduler_config,
        cache_transceiver_config=cache_transceiver_config,
        virtual_memory_pools=virtual_memory_pools,
        execution_stream=execution_stream,
        dwdp_manager=dwdp_manager,
        dense_dwdp_manager=dense_dwdp_manager,
        max_num_sequences=max_num_sequences,
    )
    # Mirror the creator's gen_preemption gate (the pools were sized against
    # the same reason): an executor that cannot pause keeps the feature off
    # here instead of re-deriving a short-pool warning from its own check.
    headroom_reason = unsupported_headroom_reason(
        llm_args.scheduler_config.gen_preemption, llm_args)
    spec_config = model_engine.spec_config
    config = model_engine.model.model_config.pretrained_config
    return PyExecutor(
        execution_resources.resource_manager,
        execution_resources.scheduler,
        model_engine=model_engine,
        sampler=sampler,
        drafter=drafter,
        dist=dist,
        max_num_sequences=execution_resources.max_num_sequences,
        disable_overlap_scheduler=llm_args.disable_overlap_scheduler,
        enable_early_first_token_response=llm_args.
        enable_early_first_token_response,
        max_batch_size=max_batch_size,
        max_beam_width=max_beam_width,
        max_draft_len=spec_config.max_draft_len
        if spec_config is not None else 0,
        max_total_draft_tokens=(spec_config.tokens_per_gen_step -
                                1) if spec_config is not None else 0,
        kv_cache_transceiver=execution_resources.kv_cache_transceiver,
        transfer_budget_is_explicit=transfer_budget_is_explicit,
        guided_decoder=guided_decoder,
        capturable_guided_decoder=capturable_guided_decoder,
        start_worker=start_worker,
        garbage_collection_gen0_threshold=garbage_collection_gen0_threshold,
        kv_connector_manager=execution_resources.kv_connector_manager,
        resource_governor_queue=resource_governor_queue,
        max_seq_len=execution_resources.max_seq_len,
        peft_cache_config=execution_resources.peft_cache_config,
        virtual_memory_pools=execution_resources.virtual_memory_pools,
        execution_stream=execution_stream,
        waiting_queue_policy=execution_resources.waiting_queue_policy,
        dwdp_manager=execution_resources.dwdp_manager,
        dense_dwdp_manager=execution_resources.dense_dwdp_manager,
        enable_kv_pool_rebalance=llm_args.kv_cache_config.
        enable_kv_pool_rebalance,
        kv_pool_rebalance_check_interval=llm_args.kv_cache_config.
        kv_pool_rebalance_config.check_interval,
        defer_generation_only_release=llm_args.kv_cache_config.
        defer_generation_only_release,
        enable_adp_dummy_fixes=should_enable_adp_dummy_fixes(mapping),
        enable_scheduler_aware_adp_dummy=should_enable_scheduler_aware_adp_dummy(
            getattr(config, "model_type", None), mapping,
            llm_args.disable_overlap_scheduler),
        enable_non_overlap_adp_forward_intent=(
            should_enable_non_overlap_adp_forward_intent(
                mapping, llm_args.disable_overlap_scheduler)),
        gen_preemption=llm_args.scheduler_config.gen_preemption
        if headroom_reason is None else None,
    )


def create_torch_sampler_args(
    *,
    max_seq_len: int,
    speculative_config: SpeculativeConfig,
    max_beam_width: int,
    disable_overlap_scheduler: bool,
    enable_async_worker: bool,
    enable_speculative_beam_history_d2h: bool,
    max_num_sequences: int,
    share_beam_search_state: bool,
    is_sampling_rank: bool = True,
    watermark_config=None,
):
    # The sampler's per-slot state is indexed by sequence slots, so it must
    # be sized identically to the executor's slot pool.
    max_draft_len = (0 if speculative_config is None else
                     speculative_config.max_draft_len)
    max_total_draft_tokens = (0 if speculative_config is None else
                              speculative_config.tokens_per_gen_step - 1)

    return TorchSampler.Args(
        max_seq_len=max_seq_len,
        max_draft_len=max_draft_len,
        max_total_draft_tokens=max_total_draft_tokens,
        max_num_sequences=max_num_sequences,
        max_beam_width=max_beam_width,
        disable_overlap_scheduler=disable_overlap_scheduler,
        enable_async_worker=enable_async_worker,
        enable_speculative_beam_history_d2h=enable_speculative_beam_history_d2h,
        watermark_config=watermark_config,
        share_beam_search_state=share_beam_search_state,
        is_sampling_rank=is_sampling_rank,
    )


def instantiate_sampler(
    engine: ModelEngine,
    llm_args: TorchLlmArgs,
    mapping: Mapping,
    *,
    max_batch_size: int,
    max_beam_width: int,
    speculative_config: SpeculativeConfig,
    max_num_sequences: Optional[int] = None,
):
    enable_async_worker = (confidential_compute_enabled()
                           or llm_args.sampler_force_async_worker)

    max_num_sequences = resolve_max_num_sequences(
        engine,
        mapping,
        max_batch_size,
        llm_args,
        max_num_sequences=max_num_sequences)

    sampler_args = create_torch_sampler_args(
        max_seq_len=engine.max_seq_len,
        speculative_config=speculative_config,
        max_beam_width=max_beam_width,
        disable_overlap_scheduler=llm_args.disable_overlap_scheduler,
        enable_async_worker=enable_async_worker,
        enable_speculative_beam_history_d2h=llm_args.
        enable_speculative_beam_history_d2h,
        max_num_sequences=max_num_sequences,
        watermark_config=getattr(llm_args, "watermark_config", None),
        # Only the last pipeline-parallel rank samples; the others need its
        # beam-search state.
        share_beam_search_state=mapping.pp_size > 1,
        is_sampling_rank=mapping.is_last_pp_rank(),
    )
    if engine.spec_config is not None and engine.spec_config.spec_dec_mode.has_spec_decoder(
    ):
        sampler = get_spec_decoder(sampler_args, engine.spec_config)
        sampler.fail_nonfinite_logits = llm_args.load_format != LoadFormat.DUMMY
        runtime_hooks = runtime_hooks_of(engine.model)
        if isinstance(sampler, SpecSampler):
            # Answered once, here: a closure over the engine would keep the model's weights reachable from
            # the sampler after the executor shuts down.
            logprobs_reason = model_target_logprobs_unsupported_reason(
                engine.model)
            sampler.bind_model_logprobs_check(lambda: logprobs_reason)
            if runtime_hooks.spec_step_fold is not None:
                sampler.bind_spec_step_fold(runtime_hooks.spec_step_fold)
            sampler.d2h_side_stream_copies = runtime_hooks.sampler_d2h_side_stream
            sampler.static_slot_ids = runtime_hooks.spec_small_h2d
            if runtime_hooks.sampler_d2h_side_stream:
                logger.info(
                    "[M3 host] spec sampler store copies on the D2H side stream"
                )
            if engine.steady_mtp_reads_output_rows:
                sampler.stores_on_side_stream = True
        return sampler

    sampler = TorchSampler(sampler_args)
    sampler.fail_nonfinite_logits = llm_args.load_format != LoadFormat.DUMMY
    return sampler


_ATTN_MODULES = frozenset({
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_qkv",
    "attn_dense",
    "cross_attn_q",
    "cross_attn_k",
    "cross_attn_v",
})
_MLP_MODULES = frozenset({
    "mlp_h_to_4h",
    "mlp_4h_to_h",
    "mlp_gate",
    "mlp_gate_up",
})


def _compute_num_lora_modules(pretrained_config,
                              all_target_modules: list[str]) -> int:
    """Compute the total number of LoRA module-layer slots for cache sizing.

    For models with per-layer block_configs (e.g. Nemotron-NAS / DeciLM),
    layers with no_op or replace_with_linear attention/FFN cannot host LoRA
    adapters, so they are excluded from the count.  For all other models,
    falls back to the uniform num_hidden_layers x len(target_modules).
    """
    num_layers = pretrained_config.num_hidden_layers
    block_configs = getattr(pretrained_config, "block_configs", None)

    if block_configs is None:
        return num_layers * len(all_target_modules)

    attn_modules = [m for m in all_target_modules if m in _ATTN_MODULES]
    mlp_modules = [m for m in all_target_modules if m in _MLP_MODULES]
    other_modules = [
        m for m in all_target_modules
        if m not in _ATTN_MODULES and m not in _MLP_MODULES
    ]

    def _has_lora_capable_attn(bc):
        return not bc.attention.no_op and not bc.attention.replace_with_linear

    def _has_lora_capable_ffn(bc):
        return not bc.ffn.no_op and not bc.ffn.replace_with_linear

    layers_with_attn = sum(1 for bc in block_configs
                           if _has_lora_capable_attn(bc))
    layers_with_mlp = sum(1 for bc in block_configs
                          if _has_lora_capable_ffn(bc))

    total = (layers_with_attn * len(attn_modules) +
             layers_with_mlp * len(mlp_modules) +
             num_layers * len(other_modules))

    logger.info(f"LoRA module-layer count: {total} "
                f"(attn: {layers_with_attn}x{len(attn_modules)}, "
                f"mlp: {layers_with_mlp}x{len(mlp_modules)}, "
                f"other: {num_layers}x{len(other_modules)}, "
                f"uniform would be {num_layers * len(all_target_modules)})")
    return total


def _infer_shared_expert_size_from_adapter(adapter_dir: str) -> int:
    """Infer shared expert intermediate size from LoRA adapter weights.

    Scans the adapter for shared_expert.down_proj lora_A weights and
    returns the global (unsharded) intermediate size. This is more reliable
    than the model config, which may not match the adapter (e.g., upcycled
    models).
    """
    import json

    try:
        from tensorrt_llm.models.convert_utils import (get_model_path,
                                                       load_state_dict)
        model_path = get_model_path(adapter_dir, "adapter_model")
        if model_path is None:
            return 0
        adapter_weights = load_state_dict(model_path)
        if adapter_weights is None:
            return 0
        for key, tensor in adapter_weights.items():
            if 'shared_expert' in key and 'down_proj' in key and 'lora_A' in key:
                adapter_config_path = os.path.join(adapter_dir,
                                                   "adapter_config.json")
                with open(adapter_config_path) as f:
                    rank = json.load(f).get("r", 0)
                if rank > 0:
                    return tensor.shape[1] if tensor.shape[
                        0] == rank else tensor.shape[0]
    except Exception as e:
        logger.debug(f"Failed to infer shared expert size from adapter: {e}")
    return 0


def _try_infer_num_experts(model_config: ModelConfig) -> int:
    """
    Attempt to infer the number of experts from the model configuration.

    Different MoE models use different attribute names for storing the number of experts,
    so this function checks for various possible names and returns a default of 1 if none are found.
    However, this function is not exhaustive and may miss some cases, so it should be revised.
    """
    config = getattr(model_config, 'pretrained_config', model_config)

    expert_attr_names = [
        'num_experts', 'num_local_experts', 'moe_num_experts',
        'experts_per_router'
    ]
    num_experts = None
    for attr_name in expert_attr_names:
        if hasattr(config, attr_name):
            num_experts = getattr(config, attr_name)
            break

    # Default to 1 for non-MoE models or if no experts attribute is found
    if num_experts is None:
        return 1

    return num_experts


_DEFAULT_TORCH_MEM_SAFETY_MARGIN = 1024**3


def _adjust_torch_mem_fraction(
        safety_margin: Optional[int] = None) -> Optional[float]:
    """Cap PyTorch at the memory free at setup plus its reserve, minus a safety margin.

    ``safety_margin`` is the model's declared margin in bytes
    (``RuntimeHooks.torch_mem_safety_margin``); None uses 1 GiB. Either is
    clamped to the memory free at this point.
    """
    # If true, adjust PyTorch CUDA memory fraction to correspond to the
    # total GPU memory minus the statically allocated engine memory.
    # If false, set the PyTorch CUDA memory fraction to 1.0.
    _limit_torch_cuda_mem_fraction: bool = True

    # FIXME: PyTorch only uses the garbage_collection_threshold setting
    #        if a memory fraction is set, cf.
    #   https://github.com/pytorch/pytorch/blob/cd995bfb2aac8891465809be3ce29543bd524287/c10/cuda/CUDACachingAllocator.cpp#L1357
    logger.debug("Setting PyTorch memory fraction to 1.0")
    torch.cuda.set_per_process_memory_fraction(1.0)

    # FIXME: As soon as
    #     torch.cuda._set_allocator_settings (added in PyTorch 2.8.0-rc1)
    #   or a similar API is available, the warning below should be removed
    #   and the allocator GC threshold be set via the new API instead.
    torch_allocator_config = os.environ.get("PYTORCH_ALLOC_CONF", "")
    torch_mem_threshold_advised = (
        torch.cuda.get_allocator_backend() == "native"
        and "expandable_segments:True" not in torch_allocator_config)
    torch_mem_threshold_set = "garbage_collection_threshold:" in torch_allocator_config
    if torch_mem_threshold_advised and not torch_mem_threshold_set:
        logger.warning(
            "It is recommended to incl. 'garbage_collection_threshold:0.???' or 'backend:cudaMallocAsync'"
            " or 'expandable_segments:True' in PYTORCH_ALLOC_CONF.")

    # NOTE: Even if a memory threshold was not set (cf. warning above), setting a memory
    #       fraction < 1.0 is beneficial, because
    #         https://github.com/pytorch/pytorch/blob/5228986c395dc79f90d2a2b991deea1eef188260/c10/cuda/CUDACachingAllocator.cpp#L2719
    #       and
    #         https://github.com/pytorch/pytorch/blob/5228986c395dc79f90d2a2b991deea1eef188260/c10/cuda/CUDACachingAllocator.cpp#L1240
    #       lead PyTorch to release all unused memory before hitting the set fraction. This
    #       still mitigates OOM, although at a higher performance impact, because it
    #       effectively resets the allocator cache.
    if not _limit_torch_cuda_mem_fraction:
        return None
    mem_reserved = torch.cuda.memory_reserved()
    mem_free, mem_total = torch.cuda.mem_get_info()
    # Keep room outside the PyTorch cap for driver allocations made after setup
    # (streams, events, copy launches in the KV cache manager and transfer agents),
    # up to the free memory, so the cap never drops below what PyTorch holds.
    if safety_margin is None:
        safety_margin = _DEFAULT_TORCH_MEM_SAFETY_MARGIN
    safety_margin = min(safety_margin, mem_free)
    mem_torch_max = mem_free + mem_reserved - safety_margin
    mem_torch_fraction = mem_torch_max / mem_total
    logger.info(
        f"Setting PyTorch memory fraction to {mem_torch_fraction} ({mem_torch_max / 1024**3} GiB)"
    )
    torch.cuda.set_per_process_memory_fraction(mem_torch_fraction)
    return mem_torch_fraction
