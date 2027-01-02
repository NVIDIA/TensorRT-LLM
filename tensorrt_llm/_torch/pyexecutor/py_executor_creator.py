# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
import gc
import importlib
import os
import platform
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import torch
from strenum import StrEnum

import tensorrt_llm
from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._startup_errors import OomKind, out_of_memory_kind
from tensorrt_llm._torch.modules.dwdp import dwdp_global_rank
from tensorrt_llm._torch.modules.dwdp.dense.config import DenseConfig
from tensorrt_llm._torch.modules.dwdp.dense.gate import validate_dense_gate
from tensorrt_llm._torch.modules.dwdp.dense.manager import (
    DenseDwdpManager, dense_group, get_global_dense_dwdp_manager)
from tensorrt_llm._torch.modules.dwdp.dense.types import DenseMode
from tensorrt_llm._torch.pyexecutor.model_loader import (has_deferred_tensors,
                                                         is_deferred_tensor)
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager, KVCacheCompressionManager, ResourceManagerType)
from tensorrt_llm._utils import (get_sm_version, local_mpi_comm, local_mpi_size,
                                 mpi_disabled, normalize_disagg_role)
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import (CacheTransceiverConfig,
                                          CapacitySchedulerPolicy,
                                          ContextChunkingPolicy,
                                          ExecutorMemoryType,
                                          GuidedDecodingConfig, KvCacheConfig,
                                          SpeculativeConfig, TorchLlmArgs)
from tensorrt_llm.llmapi.tokenizer import (TokenizerBase,
                                           _llguidance_tokenizer_info,
                                           _xgrammar_tokenizer_info)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization import QuantAlgo
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator

if TYPE_CHECKING:
    from tensorrt_llm.executor.ipc import IpcQueue
    from tensorrt_llm.llmapi.llm_args import (KvCacheConnectorAdmissionConfig,
                                              StoreHostDonorConfig)

    from ..models.checkpoints.base_checkpoint_loader import BaseCheckpointLoader

from ..attention.backends.fp4_mla.config import \
    FP4_BLOCK_SIZE as FP4_MLA_QUANTIZATION_TILE_SIZE
from ..attention.backends.fp4_mla.config import FP4_MLA_TOKENS_PER_BLOCK
from ..attention.backends.interface import AttentionRuntimeFeatures
from ..attention.backends.utils import get_attention_backend
from ..distributed import Distributed
from ..distributed.communicator import ReduceOp
from ..host_completion import host_completion_policy
from ..memory.monitor import pools as monitor_pools
from ..memory.monitor import providers as monitor_providers
from ..memory.monitor import schema as monitor_schema
from ..memory.monitor import settings as monitor_settings
from ..memory.monitor import startup as monitor_startup
from ..memory.monitor import tagging as monitor_tagging
from ..memory.monitor import triggers as monitor_triggers
from ..memory.oom_kv_borrow import OomKvCacheBorrower
from ..models.modeling_utils import declares_recurrent_state, timing_metric
from ..speculative import (get_num_extra_kv_tokens, get_spec_drafter,
                           get_spec_resource_manager,
                           should_use_separate_draft_kv_cache)
from ..virtual_memory import scope as virtual_memory_scope
from ._util import (KvCacheCreator, _adjust_torch_mem_fraction,
                    create_py_executor_instance, create_py_executor_resources,
                    instantiate_sampler, is_agg_helix, is_disagg_enabled,
                    is_mla, kv_cache_manager_v2_incompatible_features)
from .config_utils import (is_decode_only, is_minimax_m3,
                           resolve_cache_transceiver_config,
                           uses_fp4_mla_attention, uses_vswa_kv_cache_layout)
from .connectors.kv_cache_connector import (KvCacheConnectorManager,
                                            KvCacheConnectorScheduler)
from .connectors.registry import uses_connector
from .dwdp import DwdpManager, get_global_dwdp_manager
from .engine.cuda_graph import decode_tokens_per_forward
from .engine.runners.decoder.inputs import uses_full_generation_page_table
from .guided_decoder import CapturableGuidedDecoder, GuidedDecoder
from .hang_diagnostics import monitor_executor_initialization
from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from .model_engine import ModelEngine
from .model_loader import ModelLoader, construct_checkpoint_loader
from .py_executor import PyExecutor
from .runtime_hooks import runtime_hooks_of
from .sampler.ops.flashinfer import start_sampling_module_build
from .scheduled_encoder_executor import ScheduledEncoderExecutor
from .scheduler import gen_preemption
from .store_host_donor import (DISABLE_ENV, StoreHostDonor, active_donor,
                               close_active_donor, cpu_numa_nodes,
                               node_numa_disagreement, start_store_host_donor)

_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS = (90, 100, 103, 107, 120, 121)
_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS = (90, 100, 103, 107, 120)
_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS_STR = "/".join(
    f"SM{sm_version}"
    for sm_version in _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS)
_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS_STR = "/".join(
    f"SM{sm_version}"
    for sm_version in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS)


def _validate_fp4_mla_chunk_unit(
        model_config, ctx_chunk_config: Optional[Tuple[StrEnum, int]]) -> None:
    """Require a tile-aligned chunk unit for FP4 MLA chunked prefill.

    The schedulers round every non-final context chunk that the token budget
    or the context length truncates down to a multiple of the chunk unit, and
    the hybrid FP4 MLA manager aligns snapshot points (which end forced
    chunks) to cache blocks. A tile-aligned unit therefore keeps every
    non-final chunk on a whole FP4 quantization tile; only the final chunk of
    a request may end inside a tile, which the HP pool holds.
    """
    if ctx_chunk_config is None or not uses_fp4_mla_attention(model_config):
        return
    chunk_unit_size = ctx_chunk_config[1]
    if chunk_unit_size % FP4_MLA_QUANTIZATION_TILE_SIZE != 0:
        raise ValueError(
            "NVFP4 MLA chunked prefill requires a context chunk unit that is "
            f"a multiple of {FP4_MLA_QUANTIZATION_TILE_SIZE}, got "
            f"{chunk_unit_size}.")


def _fp4_mla_block_reuse_blocker(model_config, *,
                                 enable_chunked_prefill: bool) -> Optional[str]:
    """Why FP4 MLA cannot reuse KV cache blocks, or ``None`` if it can.

    A reused prefix must end on a full 16-token FP4 quantization tile. A
    dense FP4 MLA cache claims whole cache blocks only. On hybrid
    linear-attention models (Kimi K3) the prefix ends on a recurrent-state
    snapshot, which the cache manager places on a cache block. The cached
    prefix is attended through MLA context partitions read back from the
    FP4 pages, with or without chunked prefill. Hybrid models keep block
    reuse tied to chunked prefill, the only combination validated with
    their recurrent-state snapshots.
    """
    if declares_recurrent_state(model_config) and not enable_chunked_prefill:
        return ("hybrid linear-attention models reuse FP4 MLA cache blocks "
                "only with chunked prefill; set enable_chunked_prefill=True")
    return None


class _ExecutorMemoryMonitor:
    """Currently this focuses on tracking memory usage and related errors."""

    def __init__(self):
        self._total_gpu_memory_bytes = torch.cuda.mem_get_info()[1]
        self._samples: list[monitor_startup.StageSample] = []
        # The memory monitor reuses these names and suggestions in its reports.
        monitor_startup.set_stage_advice(
            {
                k.value: v
                for k, v in self.memory_type_friendly_names.items()
            },
            {
                k.value: v
                for k, v in self.memory_type_tuning_suggestion.items()
            },
        )

    @staticmethod
    def _bytes_to_gib(bytes: int) -> float:
        return bytes / (1024)**3

    memory_type_friendly_names = {
        ExecutorMemoryType.SAMPLER: "Sampler",
        ExecutorMemoryType.DRAFTER: "Drafter",
        ExecutorMemoryType.GUIDED_DECODER: "Guided Decoder",
        ExecutorMemoryType.SPEC_RESOURCES: "Speculative decoding resources",
        ExecutorMemoryType.INIT_KV_CACHE:
        "Initial KV Cache (temporary for KV cache size estimation)",
        ExecutorMemoryType.INIT_EXTRA_RESOURCES:
        "Additional executor resources (temporary for KV cache size estimation)",
        ExecutorMemoryType.MODEL_EXTRA: "Model resources created during usage",
        ExecutorMemoryType.EXTRA_RESOURCES: "Additional executor resources",
        ExecutorMemoryType.KV_CACHE: "KV cache",
        ExecutorMemoryType.MODEL_ENGINE_MAIN: "Model",
    }

    creation_stage_metric_names = {
        ExecutorMemoryType.SAMPLER: "sampler_creation_seconds",
        ExecutorMemoryType.DRAFTER: "speculative_drafter_creation_seconds",
        ExecutorMemoryType.GUIDED_DECODER: "guided_decoder_creation_seconds",
        ExecutorMemoryType.SPEC_RESOURCES:
        "speculative_decoding_resource_manager_creation_seconds",
        ExecutorMemoryType.INIT_KV_CACHE: "initial_kv_cache_creation_seconds",
        ExecutorMemoryType.INIT_EXTRA_RESOURCES:
        "initial_py_executor_creation_seconds_for_kv_cache_estimation",
        ExecutorMemoryType.MODEL_EXTRA:
        "kv_cache_capacity_configuration_seconds",
        ExecutorMemoryType.EXTRA_RESOURCES:
        "final_py_executor_creation_seconds",
        ExecutorMemoryType.KV_CACHE: "final_kv_cache_creation_seconds",
        ExecutorMemoryType.MODEL_ENGINE_MAIN: "model_engine_creation_seconds",
    }

    # Suggestion to reduce component memory usage
    memory_type_tuning_suggestion = {
        ExecutorMemoryType.SAMPLER:
        "reduce max_seq_len and/or max_attention_window_size",
        ExecutorMemoryType.DRAFTER:
        "reduce max_seq_len and/or max_draft_len",
        ExecutorMemoryType.SPEC_RESOURCES:
        "reduce max_seq_len and/or max_batch_size",
        ExecutorMemoryType.KV_CACHE:
        "reduce free_gpu_memory_fraction",
        ExecutorMemoryType.INIT_KV_CACHE:
        "reduce max_num_tokens",
        ExecutorMemoryType.MODEL_ENGINE_MAIN:
        ("reduce max_num_tokens and/or shard the model weights across GPUs by enabling "
         "pipeline and/or tensor parallelism"),
        ExecutorMemoryType.INIT_EXTRA_RESOURCES:
        "reduce max_num_tokens",
        ExecutorMemoryType.EXTRA_RESOURCES:
        "reduce max_num_tokens",
        ExecutorMemoryType.MODEL_EXTRA:
        "reduce encoder_max_num_tokens (defaults to max_num_tokens) and/or max_num_tokens",
    }

    def _maybe_explain_if_oom(
            self, e: Exception,
            failed: monitor_startup.StageSample) -> Optional[str]:
        # The same test startup classification and the memory monitor use;
        # host-memory failures get no GPU memory explanation.
        kind = out_of_memory_kind(e)
        if kind is None or kind is OomKind.HOST:
            return None
        if (isinstance(e, RuntimeError) and "Failed, NCCL error" in str(e) and
                "unhandled cuda error (run with NCCL_DEBUG=INFO for details)"
                in str(e)):
            return f"Executor creation failed with NCCL error: {str(e)}"
        msg = "Executor creation failed due to insufficient GPU memory."

        failed_growth = (
            "Process memory change by exception handling: "
            f"{monitor_schema.signed_gib(failed.process_taken)} GiB"
            if failed.process_taken is not None else
            "Process memory change by exception handling: unavailable")
        seen_stages: set[str] = set()
        suggestions: list[str] = []
        for sample in (*self._samples, failed):
            if sample.stage in seen_stages:
                continue
            seen_stages.add(sample.stage)
            if sample.stage in self.memory_type_tuning_suggestion:
                suggestions.append(
                    f"  {sample.stage}: {self.memory_type_tuning_suggestion[sample.stage]}"
                )
        completed_lines = [
            sample.format_completed() for sample in self._samples
        ]
        if any(sample.process_taken is None for sample in self._samples):
            completed_lines.append(monitor_startup.DEVICE_WIDE_NOTE)
        failed_name = self.memory_type_friendly_names.get(
            failed.stage, failed.name)
        msg = "\n".join([
            msg,
            "",
            f"The following component could not be created: {failed_name}",
            f"Total GPU memory (GiB): {self._bytes_to_gib(self._total_gpu_memory_bytes):.2f}",
            f"Free GPU memory before component creation attempt (GiB): {self._bytes_to_gib(failed.free_before):.2f}",
            "",
            failed_growth,
            "",
            "Previously created components and net GPU memory change:",
            *completed_lines,
            "",
            ("Please refer to the TensorRT LLM documentation for information on how "
             "to control the memory usage through TensorRT LLM configuration options. "
             "Possible options include:"),
            *suggestions,
        ])
        return msg

    @contextmanager
    def observe_creation_stage(self, current_stage: ExecutorMemoryType):
        """Catches OOM and prints instructive message."""

        free_gpu_memory_bytes_pre = torch.cuda.mem_get_info()[0]
        monitor_process_pre = monitor_startup.begin_stage(current_stage.value)
        friendly_name = self.memory_type_friendly_names.get(
            current_stage, current_stage.value)

        try:
            # Tag what the step allocates so the memory monitor can name its
            # owner; a no-op unless the monitor is in full mode.
            with monitor_tagging.tag(current_stage.value):
                yield
        except Exception as e:
            failed = monitor_startup.record_stage(current_stage.value,
                                                  free_gpu_memory_bytes_pre,
                                                  None,
                                                  monitor_process_pre,
                                                  name=friendly_name)
            explanation = self._maybe_explain_if_oom(e, failed)
            if explanation is None:
                raise  # not an OOM
            raise RuntimeError(explanation) from e
        else:
            free_gpu_memory_bytes_post = torch.cuda.mem_get_info()[0]
            sample = monitor_startup.record_stage(current_stage.value,
                                                  free_gpu_memory_bytes_pre,
                                                  free_gpu_memory_bytes_post,
                                                  monitor_process_pre,
                                                  name=friendly_name)
            self._samples.append(sample)


def _check_dense_dwdp_launch(llm_args: TorchLlmArgs) -> Optional[DenseMode]:
    """Run the dense DWDP launch gate if ``dwdp_config.enable_dense`` asks for it.

    It runs before the DWDP manager, the standalone dense DWDP manager and the
    model are built, so a launch whose host dense DWDP cannot serve fails
    before the weights load; ``TorchLlmArgs.validate_dwdp_launch`` already
    refused what the arguments alone rule out.

    Returns:
        The mode dense DWDP runs in: attached to expert DWDP
        (``dwdp_config.enable_experts``) or standalone on an attention-DP
        instance. None when dense DWDP is not requested.

    Raises:
        ValueError: Dense DWDP is requested and the host violates one of its
            requirements (see ``validate_dense_gate``).
    """
    dwdp_config = llm_args.dwdp_config
    if dwdp_config is not None and dwdp_config.enable_dense:
        return validate_dense_gate(llm_args)
    return None


_AGG_HELIX_SPARSE_ERROR = (
    "Aggregated Helix context parallelism supports dense MLA only. Every sparse "
    "attention algorithm is rejected, including skip_softmax: it keeps dense MLA "
    "but is not yet supported with aggregated Helix. Helix with sparse attention "
    "requires disaggregated serving.")


def _validate_agg_helix_args(llm_args: TorchLlmArgs) -> None:
    """Reject aggregated Helix settings that are known before weights load.

    The checks that need the loaded model (MLA architecture, sparse attention
    supplied by the checkpoint, and the engine's chunked-prefill and KV cache
    manager choices) run again after the model engine is built.
    """
    if get_sm_version() < 100:
        raise NotImplementedError(
            "Aggregated Helix context parallelism requires SM100 or newer.")
    if getattr(llm_args.sparse_attention_config, "algorithm", None) is not None:
        raise NotImplementedError(_AGG_HELIX_SPARSE_ERROR)
    if not llm_args.enable_chunked_prefill:
        raise ValueError(
            "Aggregated Helix context parallelism requires chunked prefill; "
            "set enable_chunked_prefill=True.")
    if llm_args.kv_cache_config.use_kv_cache_manager_v2 is False:
        raise ValueError(
            "Aggregated Helix context parallelism requires KVCacheManagerV2; "
            "set kv_cache_config.use_kv_cache_manager_v2=True.")


def _flashinfer_one_engine_spec_supported(attn_backend: str,
                                          spec_config) -> bool:
    """Whether this speculation is qualified on the FlashInfer target backend.

    DFlash remains unqualified regardless of its draft attention backend or
    cache ownership. Its VANILLA and FA4 backends own private context buffers,
    but that does not establish FlashInfer serving-scale qualification.

    Other speculative modes are admitted when they do not need a separate
    draft KV cache manager. The overlap scheduler has an independent guard.
    """
    if spec_config is None or attn_backend != "FLASHINFER":
        return True
    if spec_config.spec_dec_mode.is_dflash():
        return False
    return not should_use_separate_draft_kv_cache(spec_config)


def _connector_runs_speculative_prefill_only(
        spec_config: Optional[SpeculativeConfig], worker_cls: type,
        scheduler_cls: Optional[type],
        cache_transceiver_config: Optional[CacheTransceiverConfig],
        use_kv_cache_manager_v2: bool | str) -> bool:
    """Whether a KV connector may run next to this speculative decoding.

    A context-only request on a disaggregated context server never rejects a
    draft token, so the connector's append-only page deltas stay valid.
    One-model MTP and EAGLE3 keep their draft KV in the target pool, which the
    connector registers. Generation work is refused at admission and at the
    connector boundary (`KvCacheConnectorManager.speculative_prefill_only`).

    Args:
        spec_config: The resolved speculative config, or None.
        worker_cls: The connector worker class.
        scheduler_cls: The connector scheduler class.
        cache_transceiver_config: The cache transceiver config, whose backend
            marks a disaggregated server.
        use_kv_cache_manager_v2: `kv_cache_config.use_kv_cache_manager_v2`
            (True, False or "auto").

    Returns:
        True when the connector runs in the speculative-prefill-only mode.
    """
    if use_kv_cache_manager_v2 is False:
        # The speculative-prefill-only mode requires V2.
        return False
    if spec_config is None or (spec_config.max_draft_len or 0) <= 0:
        return False
    mode = spec_config.spec_dec_mode
    if not (mode.is_mtp_one_model() or mode.is_eagle3_one_model()):
        return False
    return (is_disagg_enabled(cache_transceiver_config)
            and KvCacheConnectorManager.declares_speculative_prefill(
                worker_cls, scheduler_cls))


def _refuse_speculation_next_to_connector(
        spec_config: Optional[SpeculativeConfig],
        use_kv_cache_manager_v2: bool | str, speculative_prefill_only: bool,
        connector: KvCacheConnectorManager) -> None:
    """Refuse speculative decoding next to a connector that moves KV.

    Rejected draft tokens free page slots that the next allocating request
    takes, but the connector only learns of appended pages, so it would keep
    addressing a slot another request owns. The speculative-prefill-only mode,
    a capacity-only connector, which registers no KV pages, and DSpark on a
    context-only server, which never rejects a draft and recomputes its drafter
    window on a prefix hit, are exempt.

    Args:
        spec_config: The resolved speculative config, or None.
        use_kv_cache_manager_v2: `kv_cache_config.use_kv_cache_manager_v2`.
        speculative_prefill_only: Whether the connector runs in that mode.
        connector: The constructed connector manager.

    Raises:
        NotImplementedError: If speculation would run next to a KV-moving
            connector outside the speculative-prefill-only mode.
    """
    context_only_dspark = (connector.context_only is True
                           and spec_config is not None
                           and spec_config.spec_dec_mode.is_dspark())
    if (spec_config is None or (spec_config.max_draft_len or 0) <= 0
            or use_kv_cache_manager_v2 is not True or speculative_prefill_only
            or context_only_dspark or connector.capacity_only):
        return
    raise NotImplementedError(
        "KV connector is not supported with speculative decoding. "
        "One-model MTP or EAGLE3 is supported on a disaggregated "
        "context server when the connector scheduler and worker "
        "both declare supports_speculative_prefill=True, and DSpark on a "
        "server with kv_connector_config.context_only=True. Otherwise "
        "disable speculative decoding to run a connector.")


def _validate_speculative_connector(spec_config: Optional[SpeculativeConfig],
                                    use_kv_cache_manager_v2: bool | str,
                                    speculative_prefill_only: bool,
                                    connector: KvCacheConnectorManager) -> None:
    """Validate the connector against speculative decoding, or shut it down and re-raise.

    The connector's worker and scheduler already exist, so a refusal releases
    them before re-raising.

    Args:
        spec_config: The resolved speculative config, or None.
        use_kv_cache_manager_v2: `kv_cache_config.use_kv_cache_manager_v2`.
        speculative_prefill_only: Whether the connector runs in that mode.
        connector: The constructed connector manager.

    Raises:
        NotImplementedError: From `_refuse_speculation_next_to_connector`.
        ValueError: From `_validate_speculative_connector_role`.
    """
    try:
        _validate_speculative_connector_role(connector)
        _refuse_speculation_next_to_connector(spec_config,
                                              use_kv_cache_manager_v2,
                                              speculative_prefill_only,
                                              connector)
    except (NotImplementedError, ValueError):
        connector.shutdown()
        raise


def _validate_connector_admission_query(
        admission_query: Optional["KvCacheConnectorAdmissionConfig"],
        connector: KvCacheConnectorManager, scheduler_cls: Optional[type],
        disable_overlap_scheduler: bool) -> None:
    """Refuse admission-time connector queries next to the overlap scheduler.

    This runs before KV cache estimation and warmup, and shuts the connector
    down before it raises. The executor repeats the check once it binds the
    connector (`PyExecutor._check_admission_query_config`). This check skips
    every case where the executor only warns. These are attention DP, a
    capacity-only role, and a connector without `supports_admission_query`.
    A scheduler that implements `reserve_prefix` may reserve its prefix
    instead, which the executor decides later, so this check leaves it to the
    executor.

    Args:
        admission_query: `kv_connector_config.admission_query`.
        connector: The constructed connector manager.
        scheduler_cls: The connector scheduler class, or None.
        disable_overlap_scheduler: The resolved
            `llm_args.disable_overlap_scheduler`.

    Raises:
        NotImplementedError: When the overlap scheduler is on and the
            executor would ask this connector at admission.
    """
    if (admission_query is None or disable_overlap_scheduler
            or not connector.admission_query_capable
            or connector.capacity_only):
        return
    if getattr(scheduler_cls, "reserve_prefix",
               None) is not KvCacheConnectorScheduler.reserve_prefix:
        return
    connector.shutdown()
    raise NotImplementedError("kv_connector_config.admission_query requires "
                              "disable_overlap_scheduler=True")


def _validate_connector_kv_cache_manager(
        connector: KvCacheConnectorManager, *, enable_attention_dp: bool,
        speculative_prefill_only: bool, max_beam_width: int,
        capacity_scheduler_policy: CapacitySchedulerPolicy,
        use_kv_cache_manager_v2: bool | str) -> None:
    """Validate the KV cache manager a KV-moving connector needs, or shut it down and re-raise.

    A capacity-only connector moves no KV and is not checked.

    Args:
        connector: The constructed connector manager.
        enable_attention_dp: Whether attention DP is enabled.
        speculative_prefill_only: Whether the connector runs in that mode.
        max_beam_width: The configured beam width.
        capacity_scheduler_policy: The configured capacity scheduler policy.
        use_kv_cache_manager_v2: `kv_cache_config.use_kv_cache_manager_v2`.

    Raises:
        ValueError: Attention DP or speculative prefill would fall back to V1.
        NotImplementedError: V1 with a policy other than GUARANTEED_NO_EVICT.
    """
    if connector.capacity_only:
        return
    try:
        if enable_attention_dp or speculative_prefill_only:
            incompatible = kv_cache_manager_v2_incompatible_features(
                max_beam_width)
            if incompatible:
                raise ValueError(
                    "KV connector attention-DP/speculative-prefill mode requires KVCacheManagerV2; "
                    f"disable {', '.join(incompatible)} to prevent fallback to V1."
                )
        if (capacity_scheduler_policy
                != CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
                and use_kv_cache_manager_v2 is False):
            raise NotImplementedError(
                "KV connector in this configuration is only supported with the "
                "GUARANTEED_NO_EVICT capacity scheduler policy. Set "
                "kv_cache_config.use_kv_cache_manager_v2=True to use another policy."
            )
    except (NotImplementedError, ValueError):
        connector.shutdown()
        raise


def _validate_speculative_connector_role(
        connector: KvCacheConnectorManager) -> None:
    """Reject a speculative KV-moving connector on a known generation server."""
    if not connector.speculative_prefill_only or connector.capacity_only:
        return
    role = normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
    if role == "generation":
        raise ValueError(
            "A generation server cannot use a speculative-prefill-only KV connector; "
            "use a capacity_only connector role or disable the connector.")
    if role != "context":
        logger.warning(
            "KV connector speculative-prefill-only mode has an unknown server role; "
            "only context-only requests can be admitted. Set TRTLLM_DISAGG_ROLE=context."
        )


ALLOW_UNCORRECTED_OVERLAP_SPEC_ENV_VAR = "TRTLLM_ALLOW_UNCORRECTED_OVERLAP_SPEC"


def _overlap_spec_kv_lengths_uncorrected(attn_backend: str,
                                         spec_config,
                                         disable_overlap_scheduler: bool,
                                         sparse_attention_config=None) -> bool:
    """Whether overlap decode would run this speculation on stale KV lengths.

    With the overlap scheduler on, generation rows are prepared before
    acceptance is known, so their KV lengths assume every draft token was
    accepted and have to be corrected afterwards. Backends that expose
    ``kv_lens_cuda`` are corrected unconditionally by the model engine. The
    other correction hook, ``apply_spec_decode_kv_lens_offsets``, is opt-in:
    it returns immediately unless the engine also put this configuration on
    the full generation page table, which only happens for speculation
    configs that share the target KV cache. For every other one-engine
    speculation on such a backend the correction is a silent no-op, decode
    attends KV slots that were never committed, and the engine returns wrong
    tokens with no error anywhere -- hence a refusal rather than a fallback.
    """
    if spec_config is None or disable_overlap_scheduler:
        return False
    if not spec_config.spec_dec_mode.use_one_engine():
        return False
    # Resolved exactly as the runtime resolves it: with lowered sparse params
    # when sparse attention is configured (a sparse config replaces the dense
    # backend in its slot with a sparse backend whose metadata owns its own
    # KV-length handling), and with the fallback to TRTLLM when the requested
    # backend is unavailable.
    if sparse_attention_config is not None:
        try:
            sparse_params = sparse_attention_config.to_sparse_params()
            metadata_cls = get_attention_backend(
                attn_backend, sparse_params=sparse_params).Metadata
        except Exception:
            # Some sparse configs only lower once checkpoint-derived fields
            # are available (the engine lowers with pretrained_config, which
            # does not exist yet at this point), and some sparse backends
            # probe hardware during resolution. When the effective backend
            # cannot be resolved here, do not refuse: no sparse metadata
            # class relies on the opt-in correction hook this guard is
            # about, and a real resolution error still fails engine
            # construction in its established place.
            return False
    else:
        metadata_cls = get_attention_backend(attn_backend).Metadata
    if not hasattr(metadata_cls, 'apply_spec_decode_kv_lens_offsets'):
        # This backend does not use the opt-in hook, so it cannot no-op.
        return False
    # Same predicate the engine evaluates per forward pass, on the metadata
    # class instead of an instance, so the two cannot drift apart.
    return not uses_full_generation_page_table(disable_overlap_scheduler,
                                               spec_config, metadata_cls)


def _enforce_overlap_spec_kv_correction(attn_backend: str,
                                        spec_config,
                                        disable_overlap_scheduler: bool,
                                        sparse_attention_config=None) -> None:
    """Refuse a speculation whose KV lengths overlap decode would not correct.

    The failure this prevents is silent: the engine boots, drafts and accepts
    tokens, and returns a corrupted answer. Refusing at construction is the
    only place it can still be reported.
    """
    if not _overlap_spec_kv_lengths_uncorrected(attn_backend, spec_config,
                                                disable_overlap_scheduler,
                                                sparse_attention_config):
        return
    message = (
        f"Speculation mode {spec_config.spec_dec_mode.name} on the "
        f"{attn_backend} attention backend has no KV-length correction after "
        "draft acceptance, so running it with the overlap scheduler makes "
        "decode attend KV slots that were never committed and silently "
        "return wrong tokens. Pass disable_overlap_scheduler=True to run this "
        f"speculation. Setting {ALLOW_UNCORRECTED_OVERLAP_SPEC_ENV_VAR}=1 "
        "downgrades this refusal to a warning, for experimentation only: the "
        "outputs are known to be corrupted.")
    if os.environ.get(ALLOW_UNCORRECTED_OVERLAP_SPEC_ENV_VAR, "0") == "1":
        logger.warning_once(message, key="uncorrected_overlap_spec")
        return
    raise ValueError(message)


def _rank_dspark_on_host_without_overlap(
        spec_config, disable_overlap_scheduler: bool) -> None:
    """Turn off DSpark device re-ranking when the overlap scheduler is off.

    Device re-ranking reads the previous step's device tensors, which only the
    overlap scheduler keeps. Without them it would skip every step while the
    planner ranks from an older confidence copy than host ranking uses.
    """
    if (disable_overlap_scheduler and spec_config is not None
            and getattr(spec_config, "enable_confidence_scheduling", False) and
            getattr(spec_config, "enable_fused_confidence_scheduler", False)):
        logger.info("DSpark device re-ranking needs the overlap scheduler; "
                    "ranking draft positions on the host.")
        spec_config.enable_fused_confidence_scheduler = False


_RECURRENT_SNAPSHOT_REASON = "KV cache block reuse of recurrent state"


def _force_chunk_ctx_chunk_config(
        ctx_chunk_config: Optional[tuple], chunk_unit_size: int,
        configured_policy: Optional[ContextChunkingPolicy], reason: str,
        setting: str, key: str) -> tuple:
    """Select FORCE_CHUNK for ``reason``, warning once about what it overrides.

    ``setting`` names what the user disables to keep the configured chunking.
    A configuration already forced is not reported again.
    """
    if (ctx_chunk_config is not None
            and ctx_chunk_config[0] == ContextChunkingPolicy.FORCE_CHUNK):
        # Forced already: by the configured policy, or by an earlier override,
        # which warned then.
        pass
    elif ctx_chunk_config is None:
        logger.warning_once(
            f"{reason} turns on chunked prefill with the FORCE_CHUNK policy, "
            f"although enable_chunked_prefill is False. Disable {setting} to "
            "keep chunked prefill off.",
            key=f"{key}_enables_chunking")
    elif (configured_policy is not None
          and configured_policy != ContextChunkingPolicy.FORCE_CHUNK):
        logger.warning_once(
            f"{reason} replaces scheduler_config.context_chunking_policy="
            f"{configured_policy} with FORCE_CHUNK. Disable {setting} to keep "
            "the configured policy.",
            key=f"{key}_replaces_chunking_policy")
    return (ContextChunkingPolicy.FORCE_CHUNK, chunk_unit_size)


def _snapshot_ctx_chunk_config(
    ctx_chunk_config: Optional[tuple],
    kv_cache_manager: Optional[BaseResourceManager],
    tokens_per_block: int,
    configured_policy: Optional[ContextChunkingPolicy] = None
) -> Optional[tuple]:
    """Force chunk boundaries at the built manager's snapshot points, if needed.

    The built manager says whether its snapshot points need chunk boundaries:
    SWA branch points it records (SWA layers present, no joint target/draft
    reuse), and recurrent-state snapshots under block reuse. For a model
    whose class declares recurrent state, `_create_py_executor` has already
    forced `(FORCE_CHUNK, tokens_per_block)` before building the manager;
    this also forces a manager that a model declares while its class
    declares no recurrent state, with the same unit. A configuration already
    forced is not reported again. Otherwise the configured chunking is kept
    unchanged.
    """
    if not isinstance(kv_cache_manager, KVCacheManagerV2):
        return ctx_chunk_config
    if kv_cache_manager.records_branch_snapshots:
        reason = setting = "block_reuse_config.enable_branch_snapshot"
        key = "branch_snapshot"
        # Keep the unit chosen for this model; it only aligns the chunks
        # that the scheduling budget shortens.
        chunk_unit_size = (tokens_per_block
                           if ctx_chunk_config is None else ctx_chunk_config[1])
    elif kv_cache_manager.chunks_at_snapshot_points:
        reason, setting = _RECURRENT_SNAPSHOT_REASON, "enable_block_reuse"
        key = "recurrent_snapshot"
        # Shortened chunks end on cache blocks, as for a model whose class
        # declares recurrent state.
        chunk_unit_size = tokens_per_block
    else:
        return ctx_chunk_config
    return _force_chunk_ctx_chunk_config(ctx_chunk_config, chunk_unit_size,
                                         configured_policy, reason, setting,
                                         key)


def _check_no_kv_execution(llm_args: TorchLlmArgs, mapping: Mapping) -> None:
    """Reject the settings a non-generation model cannot run with; warn on those it ignores."""
    if mapping.has_pp():
        raise ValueError(
            "Pipeline parallelism is not supported for non-generation models "
            "(pooling and mm_encoder_only); set pipeline_parallel_size=1.")
    if mapping.enable_attention_dp:
        raise ValueError(
            "Non-generation models do not support attention DP; set "
            "enable_attention_dp=False.")
    if llm_args.enable_chunked_prefill:
        logger.warning(
            "enable_chunked_prefill is ignored for non-generation models: each "
            "request runs whole in one forward, and requests longer than "
            "max_num_tokens are rejected.")


def _check_scheduled_encoder_support(llm_args: TorchLlmArgs,
                                     mapping: Mapping) -> None:
    """Reject the settings ScheduledEncoderExecutor cannot serve a non-generation model with."""
    _check_no_kv_execution(llm_args, mapping)
    if mapping.cp_size > 1:
        raise ValueError(
            "Context parallelism is not supported for non-generation models; "
            "set context_parallel_size=1.")
    runtime = llm_args.executor_runtime_config
    checks = (
        ("lora_config", llm_args.lora_config is not None),
        ("speculative_config", llm_args.speculative_config is not None),
        ("cache_transceiver_config",
         is_disagg_enabled(llm_args.cache_transceiver_config)),
        ("kv_connector_config", llm_args.kv_connector_config is not None),
        ("dwdp_config", llm_args.dwdp_config is not None),
        ("moe_config.load_balancer", llm_args.moe_config.load_balancer
         is not None),
        ("enable_resource_governor", llm_args.enable_resource_governor),
        ("sleep_config", llm_args.sleep_config is not None),
        ("store_host_donor", llm_args.store_host_donor is not None),
        ("orchestrator_type='ray'", llm_args.orchestrator_type == "ray"),
        ("executor_runtime_config", runtime is not None
         and bool(runtime.model_dump(exclude_defaults=True))),
        ("enable_client_io_during_gpu_wait",
         llm_args.enable_client_io_during_gpu_wait),
    )
    settings = [name for name, used in checks if used]
    if settings:
        message = (
            f"Non-generation models do not support {', '.join(settings)}; "
            "remove these settings.")
        if llm_args.orchestrator_type == "ray":
            message += (
                " AsyncLLM and TLLM_DISABLE_MPI=1 select orchestrator_type='ray' "
                "themselves; serve these models with LLM and MPI enabled.")
        raise ValueError(message)


def _executor_dist(mapping: Mapping) -> Distributed:
    """The executor's communicator, after this rank reads its host-completion setting.

    Each rank reads TLLM_HOST_COMPLETION_EVENTS (host_completion.py) before
    the communicator's first collective, so a bad value set on every rank
    stops them all here, not one rank inside a collective its peers entered.
    """
    host_completion_policy()
    return Distributed.get(mapping)


def _create_scheduled_encoder_executor(
        llm_args: TorchLlmArgs,
        checkpoint_dir: Optional[str],
        checkpoint_loader: "BaseCheckpointLoader",
        startup_timer: _StartupTimer,
        creation_metrics: dict[str, float],
        start_worker: bool = True) -> ScheduledEncoderExecutor:
    mapping = _get_mapping(llm_args.parallel_config.to_mapping())
    _check_scheduled_encoder_support(llm_args, mapping)
    dist = _executor_dist(mapping)
    startup_timer.mark_initialization("configuration_and_distributed_init")
    with startup_timer.phase("scheduled_encoder_creation",
                             metrics=creation_metrics,
                             metric_name="scheduled_encoder_creation_seconds"):
        executor = ScheduledEncoderExecutor.create(
            llm_args,
            model_path=checkpoint_dir,
            checkpoint_loader=checkpoint_loader,
            mapping=mapping,
            dist=dist,
        )
    if mapping.rank == 0:
        logger.info(f"LLM Args:\n{llm_args}")
    if start_worker:
        with startup_timer.phase("executor_start_worker",
                                 metrics=creation_metrics,
                                 metric_name="worker_start_seconds"):
            executor.start_worker()
    return executor


def _get_mapping(_mapping: Mapping) -> Mapping:
    if _mapping is None:
        mapping = Mapping(world_size=tensorrt_llm.mpi_world_size(),
                          tp_size=tensorrt_llm.mpi_world_size(),
                          gpus_per_node=tensorrt_llm.default_gpus_per_node(),
                          rank=tensorrt_llm.mpi_rank())
    else:
        mapping = copy.deepcopy(_mapping)
        mapping.rank = tensorrt_llm.mpi_rank()
    return mapping


def _validate_phi3_cache_window(model: torch.nn.Module,
                                kv_cache_config: KvCacheConfig,
                                max_seq_len: int) -> None:
    windows = kv_cache_config.max_attention_window
    if not windows:
        return
    from tensorrt_llm._torch.models.modeling_phi3 import (Phi3ForCausalLM,
                                                          phi3_attention_window)

    # Phi4MM embeds a Phi3 decoder whose window can differ from the outer config.
    decoder = next(
        (module
         for module in model.modules() if isinstance(module, Phi3ForCausalLM)),
        None)
    if decoder is None:
        return
    config = decoder.config
    window = phi3_attention_window(config)
    if window is None:
        return

    # Phi3 passes an explicit window to attention, so the cache must not
    # evict tokens inside that window between prefill and decode.
    required = min(window, max_seq_len)
    if min(windows[:config.num_hidden_layers]) < required:
        raise ValueError(
            f"Phi3 requires kv_cache_config.max_attention_window to be at least "
            f"{required} for every layer, got {windows}.")


def _extend_full_attention_windows_for_spec_decode(
    kv_cache_config: KvCacheConfig,
    spec_config: Optional[SpeculativeConfig],
    net_max_seq_len: int,
    model_engine_max_seq_len: int,
) -> None:
    max_attention_window = kv_cache_config.max_attention_window
    if spec_config is None or max_attention_window is None:
        return
    if model_engine_max_seq_len <= net_max_seq_len:
        return

    adjusted_max_attention_window = [
        model_engine_max_seq_len if window >= net_max_seq_len else window
        for window in max_attention_window
    ]
    if adjusted_max_attention_window == max_attention_window:
        return

    logger.info("Extending full-attention max_attention_window entries for "
                f"speculative decoding from {max_attention_window} to "
                f"{adjusted_max_attention_window}.")
    kv_cache_config.max_attention_window = adjusted_max_attention_window


def _describes_grammar_vocabulary(tokenizer: Optional[TokenizerBase]) -> bool:
    """Whether `tokenizer` describes the vocabulary grammars are matched
    against (see `TokenizerBase.describes_grammar_vocabulary`), rather than
    guided decoding reading it from the Hugging Face tokenizer."""
    return isinstance(tokenizer,
                      TokenizerBase) and tokenizer.describes_grammar_vocabulary


def get_guided_decoding_config(guided_decoding_backend: str,
                               tokenizer: Optional[TokenizerBase] = None):
    guided_decoding_config = None
    if guided_decoding_backend == 'xgrammar':
        assert tokenizer is not None
        guided_decoding_config = GuidedDecodingConfig(
            backend=GuidedDecodingConfig.GuidedDecodingBackend.XGRAMMAR,
            **(tokenizer.xgrammar_tokenizer_info()
               if _describes_grammar_vocabulary(tokenizer) else
               _xgrammar_tokenizer_info(tokenizer)))
    elif guided_decoding_backend == 'llguidance':
        assert tokenizer is not None
        # A tokenizer that describes its own vocabulary hands the guided
        # decoder a ready llguidance tokenizer (see `_llguidance_tokenizer`),
        # so the config carries none.
        guided_decoding_config = GuidedDecodingConfig(
            backend=GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE,
            **({} if _describes_grammar_vocabulary(tokenizer) else
               _llguidance_tokenizer_info(tokenizer)))
    elif guided_decoding_backend is not None:
        raise ValueError(
            f"Unsupported guided decoding backend {guided_decoding_backend}")
    return guided_decoding_config


def _llguidance_tokenizer(guided_decoding_config: GuidedDecodingConfig,
                          tokenizer: Optional[TokenizerBase],
                          vocab_size_padded: int):
    """The ready llguidance tokenizer of a tokenizer that describes its own
    vocabulary, or None to build it from the config's `tokenizer_str`."""
    if (guided_decoding_config.backend
            != GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE
            or not _describes_grammar_vocabulary(tokenizer)):
        return None
    return tokenizer.llguidance_tokenizer(vocab_size_padded)


def _llguidance_json_schema_lark(guided_decoding_config: GuidedDecodingConfig,
                                 tokenizer: Optional[TokenizerBase],
                                 reasoning_parser: Optional[str] = None):
    """Renders the llguidance grammar of a JSON response for a tokenizer whose
    structured responses may open with a reasoning section (Mistral's [THINK]),
    or None to constrain a JSON response from its first token.

    Only enabled when ``reasoning_parser`` is configured so the serving layer
    separates the reasoning section from ``message.content``.
    """
    if (guided_decoding_config.backend
            != GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE
            or not reasoning_parser
            or getattr(tokenizer, "renders_grammars", False) is not True):
        return None
    return tokenizer.llguidance_json_schema_lark


def _load_guided_decoding_tokenizer(llm_args: TorchLlmArgs,
                                    checkpoint_dir: str) -> TokenizerBase:
    """Load the tokenizer whose vocabulary guided decoding masks, from the checkpoint.

    A Mistral-native checkpoint (``checkpoint_format`` ``mistral`` or
    ``mistral_large_3``) with a Tekken tokenizer (``tekken.json``) is read
    through mistral-common, as its input processor reads it, whatever Hugging
    Face tokenizer files it also ships; guided decoding supports Tekken
    vocabularies only, so other checkpoints keep their Hugging Face tokenizer.
    An explicit ``custom_tokenizer`` takes precedence.

    Args:
        llm_args: The LLM arguments, for ``custom_tokenizer``,
            ``checkpoint_format`` and ``trust_remote_code``.
        checkpoint_dir: The checkpoint directory.

    Returns:
        The loaded tokenizer.
    """
    custom_tokenizer = llm_args.custom_tokenizer
    if (custom_tokenizer is None and llm_args.checkpoint_format
            in (CheckpointFormat.MISTRAL, CheckpointFormat.MISTRAL_LARGE_3)
            and os.path.isfile(os.path.join(checkpoint_dir, "tekken.json"))):
        custom_tokenizer = "mistral_common"
    if custom_tokenizer:
        from tensorrt_llm.tokenizer import load_custom_tokenizer
        return load_custom_tokenizer(
            custom_tokenizer,
            checkpoint_dir,
            trust_remote_code=llm_args.trust_remote_code)
    from tensorrt_llm.tokenizer import TransformersTokenizer
    return TransformersTokenizer.from_pretrained(
        checkpoint_dir, trust_remote_code=llm_args.trust_remote_code)


def _load_config_and_create_checkpoint_loader(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None
) -> tuple[TorchLlmArgs, "BaseCheckpointLoader", bool]:
    torch.cuda.set_per_process_memory_fraction(1.0)
    checkpoint_loader = construct_checkpoint_loader(
        llm_args.checkpoint_loader,
        llm_args.checkpoint_format,
        mx_config=llm_args.mx_config,
        checkpoint_io_policy=llm_args.checkpoint_io_policy,
        load_format=llm_args.load_format,
        partial_model_loading=llm_args.is_partial_model_loading,
    )
    llm_args, config = ModelLoader.load_config_with_defaults(
        checkpoint_dir, llm_args, checkpoint_loader)
    return llm_args, checkpoint_loader, config.is_generation


def create_encoder_executor(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None,
):
    """Create an EncoderExecutor for models using the encode-only path.

    Resolves the config, checkpoint loader and mapping, then lets
    EncoderExecutor load the model and build its runner without ModelEngine.
    Skips all decoder infrastructure (KV cache, scheduler, sampler, drafter,
    speculative decoding).

    Args:
        llm_args: Configuration arguments.
        checkpoint_dir: Path to model checkpoint.

    Returns:
        An EncoderExecutor instance ready for batch_forward() calls.
    """
    from .encoder_executor import EncoderExecutor

    llm_args, checkpoint_loader, _ = _load_config_and_create_checkpoint_loader(
        llm_args, checkpoint_dir)

    mapping = _get_mapping(llm_args.parallel_config.to_mapping())
    dist = _executor_dist(mapping)

    return EncoderExecutor.create(
        llm_args,
        model_path=checkpoint_dir,
        checkpoint_loader=checkpoint_loader,
        mapping=mapping,
        dist=dist,
    )


def log_memory_usage(stage: str):
    GB = 1 << 30
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    end, total_gpu_memory = torch.cuda.mem_get_info()
    total_used_bytes = total_gpu_memory - end
    model_bytes = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    logger.info(
        f"Memory used at {stage} (inside torch) in memory usage profiling: {model_bytes / (GB):.2f} GiB"
    )
    logger.info(
        f"Memory used at {stage} (outside torch) in memory usage profiling: {((total_used_bytes - model_bytes) if total_used_bytes > model_bytes else 0) / (GB):.2f} GiB"
    )


def _move_model_engine_metrics(py_executor: PyExecutor,
                               model_engine: ModelEngine, stage: str) -> None:
    """Move model-engine metrics into the executor under a startup stage."""
    py_executor.metrics[f"{stage}_model_engine"] = dict(model_engine.metrics)
    model_engine.metrics.clear()


def _create_py_executor_impl(
    llm_args: TorchLlmArgs,
    _startup_timer: _StartupTimer,
    _model_engine_slot: list[Optional[ModelEngine]],
    checkpoint_dir: Optional[str] = None,
    tokenizer: Optional[TokenizerBase] = None,
    profiling_stage_data: Optional[dict] = None,
    resource_governor_queue: "Optional[IpcQueue]" = None,
    start_worker: bool = True,
) -> PyExecutor | ScheduledEncoderExecutor:
    """Create and initialize a PyExecutor instance from the given LLM arguments.

    Loads model configuration, applies model-specific defaults, constructs the
    resource manager, model engine, scheduler, and decoder, then returns a fully
    initialized PyExecutor ready for inference.

    Args:
        llm_args: Configuration arguments for the PyTorch-based LLM executor.
        _model_engine_slot: Its one entry is set to the model engine once it
            is built.
        checkpoint_dir: Path to the model checkpoint directory. If None, uses
            the path specified in llm_args.
        tokenizer: Optional tokenizer instance. If None, loaded from checkpoint.
        profiling_stage_data: Optional dict for collecting per-stage memory
            profiling data during executor construction.
        resource_governor_queue: Optional queue for resource governor
            requests. When provided, it is installed before the worker thread
            starts so all ranks observe the same collective sequence.
        start_worker: False returns the warmed-up executor without its loop, for a caller
            that drives ``model_engine`` itself (the layer-wise benchmark).

    Returns:
        A fully initialized PyExecutor instance.
    """
    creation_metrics: dict[str, float] = {}
    with timing_metric("total_py_executor_creation_seconds",
                       creation_metrics), ExitStack() as startup_cleanup:
        py_executor = _create_py_executor(
            llm_args=llm_args,
            _startup_timer=_startup_timer,
            model_engine_slot=_model_engine_slot,
            startup_cleanup=startup_cleanup,
            creation_metrics=creation_metrics,
            checkpoint_dir=checkpoint_dir,
            tokenizer=tokenizer,
            profiling_stage_data=profiling_stage_data,
            resource_governor_queue=resource_governor_queue,
            start_worker=start_worker,
        )
    py_executor.metrics.update(creation_metrics)
    return py_executor


def _load_deferred_weights(model_engine: ModelEngine,
                           enable_sleep: bool) -> None:
    model = model_engine.model
    if not hasattr(model, "parameters") or not has_deferred_tensors(model):
        return
    load = getattr(model, "load_deferred_weights", None)
    if load is None:
        raise RuntimeError(
            f"{type(model).__name__} kept weights on the meta device through "
            "the load but has no load_deferred_weights()")
    if enable_sleep:
        raise RuntimeError(
            f"{type(model).__name__} defers weights past the load, which "
            "sleep mode does not support")
    deferred_params = {
        name
        for name, p in model.named_parameters() if is_deferred_tensor(p)
    }
    deferred_buffers = {
        name
        for name, b in model.named_buffers() if is_deferred_tensor(b)
    }
    load()
    still_meta = [
        name for name, p in model.named_parameters()
        if (name in deferred_params or is_deferred_tensor(p)) and p.is_meta
    ] + [
        name for name, b in model.named_buffers()
        if (name in deferred_buffers or is_deferred_tensor(b)) and b.is_meta
    ]
    if still_meta:
        raise RuntimeError(
            f"{type(model).__name__}.load_deferred_weights() left weights on "
            f"the meta device: {', '.join(still_meta[:8])}")
    torch.cuda.synchronize()
    log_memory_usage("after loading the deferred weights")


def _create_py_executor(
    llm_args: TorchLlmArgs,
    _startup_timer: _StartupTimer,
    model_engine_slot: list[Optional[ModelEngine]],
    startup_cleanup: ExitStack,
    creation_metrics: dict[str, float],
    checkpoint_dir: Optional[str] = None,
    tokenizer: Optional[TokenizerBase] = None,
    profiling_stage_data: Optional[dict] = None,
    resource_governor_queue=None,
    start_worker: bool = True,
) -> PyExecutor | ScheduledEncoderExecutor:
    """Create and initialize a PyExecutor while recording scoped metrics."""
    initial_model_engine_metrics: dict[str, float | dict[str, float]] = {}

    skip_est = os.environ.get("TRTLLM_SKIP_KV_CACHE_ESTIMATION", '0') == '1'
    with timing_metric("config_and_checkpoint_loader_initialization_seconds",
                       creation_metrics):
        llm_args, checkpoint_loader, is_generation = _load_config_and_create_checkpoint_loader(
            llm_args, checkpoint_dir)

    if not is_generation:
        return _create_scheduled_encoder_executor(llm_args,
                                                  checkpoint_dir,
                                                  checkpoint_loader,
                                                  _startup_timer,
                                                  creation_metrics,
                                                  start_worker=start_worker)

    garbage_collection_gen0_threshold = llm_args.garbage_collection_gen0_threshold
    lora_config = llm_args.lora_config
    kv_connector_config = llm_args.kv_connector_config

    scheduler_config = llm_args.scheduler_config
    # Reserve paused-request headroom only when startup prerequisites allow it.
    headroom_reason = gen_preemption.unsupported_headroom_reason(
        scheduler_config.gen_preemption, llm_args)
    if headroom_reason:
        logger.warning(
            f"[gen_preempt] GEN slot preemption disabled: {headroom_reason}")

    # Since peft_cache_config may be subject to change, avoid these changes propagate back
    # to llm_args.peft_cache_config
    peft_cache_config = copy.deepcopy(llm_args.peft_cache_config)

    assert llm_args.kv_cache_config, "Expect llm_args.kv_cache_config is not None"
    kv_cache_config = llm_args.kv_cache_config
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        # Disable KV cache reuse for deterministic mode
        kv_cache_config.enable_block_reuse = False
        kv_cache_config.enable_partial_reuse = False

    # The tokenizer is stripped from MPI kwargs in proxy.py to avoid pickle
    # failures with trust_remote_code models.  Reload it from the checkpoint
    # when guided decoding needs it.
    if (tokenizer is None and llm_args.guided_decoding_backend is not None
            and checkpoint_dir is not None):
        tokenizer = _load_guided_decoding_tokenizer(llm_args, checkpoint_dir)
        logger.info(
            "Tokenizer not provided; loaded "
            f"{type(tokenizer).__name__} from checkpoint for guided decoding")

    guided_decoding_config = get_guided_decoding_config(
        llm_args.guided_decoding_backend, tokenizer)

    enable_chunked_context = llm_args.enable_chunked_prefill

    (
        max_beam_width,
        max_num_tokens,
        max_seq_len,
        max_batch_size,
    ) = llm_args.get_runtime_sizes()

    tokens_per_block = kv_cache_config.tokens_per_block

    # The MSA kernels require a page size of 128; the Triton reference uses TRT-LLM's default
    # of 32.
    m3_sparse_config = llm_args.sparse_attention_config
    uses_msa = False
    if is_minimax_m3(m3_sparse_config):
        uses_msa = m3_sparse_config.implementation == "msa"
        tokens_per_block = 128 if uses_msa else 32
        kv_cache_config.tokens_per_block = tokens_per_block

    spec_config = llm_args.speculative_config
    if spec_config is not None and spec_config.decoding_type == "AUTO":
        from tensorrt_llm._torch.speculative import suggest_spec_config
        spec_config = suggest_spec_config(max_batch_size)

    if not llm_args.disable_overlap_scheduler and spec_config is not None:
        if not spec_config.spec_dec_mode.support_overlap_scheduler():
            logger.warning(
                f"Disable overlap scheduler for speculation mode {spec_config.spec_dec_mode.name}"
            )
            llm_args.disable_overlap_scheduler = True

    if not _flashinfer_one_engine_spec_supported(llm_args.attn_backend,
                                                 spec_config):
        if spec_config.spec_dec_mode.is_dflash():
            raise ValueError(
                "FLASHINFER target attention is not qualified for DFlash, "
                "regardless of the draft attention backend or cache ownership. "
                "Use TRTLLM target attention for DFlash.")
        raise ValueError(
            f"FLASHINFER target attention is not qualified for "
            f"{spec_config.spec_dec_mode.name}: this one-engine speculative "
            "mode needs a separate draft KV cache manager, which FLASHINFER "
            "does not support. Use TRTLLM target attention.")

    _enforce_overlap_spec_kv_correction(
        llm_args.attn_backend,
        spec_config,
        llm_args.disable_overlap_scheduler,
        sparse_attention_config=llm_args.sparse_attention_config)

    _rank_dspark_on_host_without_overlap(spec_config,
                                         llm_args.disable_overlap_scheduler)

    mapping = _get_mapping(llm_args.parallel_config.to_mapping())

    # Bridge DwdpConfig -> Mapping: ParallelConfig.to_mapping() doesn't know
    # about dwdp_size/dwdp_rank, so inject them here (before anything reads
    # mapping.dwdp_enabled / moe_ep_rank).
    #
    # dwdp_rank MUST be derived from the global DWDP rank (the global MPI
    # rank, or TRTLLM_DWDP_RANK when context workers are launched
    # independently -- see modules.dwdp.rendezvous), not mapping.rank:
    # in disaggregated serving each context worker is its own TP=1 instance
    # with mapping.rank=0, so `mapping.rank % dwdp_size` would make every
    # worker think it is DWDP rank 0 (causing e.g. cuMemMap to self-import a
    # peer handle and fail with CUDA_ERROR_NOT_SUPPORTED).
    #
    # Dense DWDP without expert DWDP (enable_experts=False) has no DWDP group:
    # the mapping keeps dwdp_size 0.
    dwdp_config = llm_args.dwdp_config
    expert_dwdp = dwdp_config is not None and dwdp_config.enable_experts
    if expert_dwdp and dwdp_config.dwdp_size > 1:
        dwdp_size = dwdp_config.dwdp_size
        dwdp_rank = dwdp_global_rank() % dwdp_size
        mapping = Mapping(**{
            **mapping.to_dict(), "dwdp_size": dwdp_size,
            "dwdp_rank": dwdp_rank
        })

    dist = _executor_dist(mapping)

    # Registers on background threads while the model loads.
    store_host_donor = _start_store_host_donor(
        llm_args.store_host_donor,
        dist,
        mapping.rank,
        environ=_donor_environ(llm_args),
        connector_protocol=_connector_protocol(llm_args))

    vm_pools = {}
    sleep_config = llm_args.sleep_config
    enable_sleep = sleep_config is not None

    cache_transceiver_config = llm_args.cache_transceiver_config
    if (is_decode_only(llm_args.sparse_attention_config)
            and not is_disagg_enabled(cache_transceiver_config)):
        raise NotImplementedError(
            "Sparse KV cache offload runs only on disaggregated generation "
            "servers. Set cache_transceiver_config, or "
            "disable sparse_attention_config.enable_kv_cache_offload.")
    if is_agg_helix(mapping, cache_transceiver_config):
        _validate_agg_helix_args(llm_args)

    has_spec_drafter = False
    if spec_config is not None:
        has_spec_drafter = spec_config.spec_dec_mode.has_spec_drafter()

        # Eagle3DecodingConfig._max_batch_size is internally managed: the
        # dynamic-tree worker pre-allocates batch-indexed CUDA buffers sized
        # by this value, and runtime indexes them with no bounds check. It
        # MUST equal the global max_batch_size to avoid OOB; we populate it
        # here as the single source of truth.
        if hasattr(spec_config, '_max_batch_size'):
            setattr(spec_config, '_max_batch_size', max_batch_size)

        # WAR for https://nvbugs/5807902 (Eagle3 disagg RMSNorm crash, closed
        # will-not-fix). Keep the blanket disable; carve out only the standalone
        # drafters, which it stranded on their private max_seq_len-dense arena.
        is_standalone_drafter = (spec_config.spec_dec_mode.is_dflash()
                                 or spec_config.spec_dec_mode.is_dspark())
        # MiniMax-M3 supports one-model Eagle3 only; its drafter shares the
        # target KV cache.
        is_m3_eagle3 = (is_minimax_m3(m3_sparse_config)
                        and spec_config.spec_dec_mode.is_eagle3_one_model())
        if ((cache_transceiver_config is not None and not is_standalone_drafter)
                or is_m3_eagle3):
            spec_config._allow_separate_draft_kv_cache = False
        # The triton reference backend runs multi-token verify through its
        # prefill builder, which cannot be CUDA-graph captured.
        if (is_m3_eagle3 and not uses_msa
                and llm_args.cuda_graph_config is not None):
            raise ValueError(
                "MiniMax-M3 Eagle3 on the triton reference backend does not "
                "support CUDA graphs; use implementation='msa' or set "
                "cuda_graph_config=None.")
        if is_m3_eagle3 and not spec_config.is_linear_tree:
            raise ValueError(
                "MiniMax-M3 Eagle3 supports the linear draft chain only.")

    # chunk_unit_size may be changed to 64 when using flash mla
    attn_runtime_features = AttentionRuntimeFeatures(
        chunked_prefill=enable_chunked_context,
        cache_reuse=kv_cache_config.enable_block_reuse,
        has_speculative_draft_tokens=has_spec_drafter,
        chunk_size=max_num_tokens,
    )
    logger.info("ATTENTION RUNTIME FEATURES: ", attn_runtime_features)

    # The dense DWDP gate runs before the DWDP block below: it picks the dense
    # DWDP mode, attached to expert DWDP or standalone without it, and rejects
    # a launch whose host dense DWDP cannot serve.
    dense_mode = _check_dense_dwdp_launch(llm_args)

    # Initialize DWDP Manager.
    #
    # TorchLlmArgs.validate_dwdp_launch already made sure that every global
    # DWDP rank is a complete, unsharded model replica owning one expert slice
    # -- `dwdp_rank = dwdp_global_rank() % dwdp_size` is only meaningful under
    # that bijection -- and that the launch runs without CUDA graphs.
    dwdp_manager: Optional[DwdpManager] = None
    if expert_dwdp:
        # Only the CuteDSL MoE implementations support DWDP (with NVFP4
        # weights), and AUTO resolves to none of them for the models DWDP
        # serves. Without one, DWDP manages no MoE layer and every rank loads
        # every expert before the launch fails.
        moe_tactic = llm_args.moe_config.tactic
        if moe_tactic is not None:
            from tensorrt_llm._torch.moe.fused_moe.moe_resolution import \
                moe_impl_request
            request = moe_impl_request(tactic=moe_tactic)
            if not any(impl_cls.capabilities.supports_dwdp
                       for impl_cls in request.impls):
                raise ValueError(
                    "DWDP requires a MoE implementation that supports it, but "
                    f"moe_config.tactic={moe_tactic!r} matches "
                    f"{request.impl_ids()}, "
                    "none of which does. Name a CuteDSL NVFP4 implementation, "
                    "for example 'cutedsl.grouped_gemm.nvfp4'.")
        elif llm_args.moe_config.backend.upper() not in ("CUTEDSL",
                                                         "CUTEDSL_FC12"):
            raise ValueError(
                "DWDP requires an MoE backend that supports it: set "
                "moe_config.backend: CUTEDSL (or CUTEDSL_FC12) with an NVFP4 "
                "checkpoint, but got "
                f"moe_config.backend={llm_args.moe_config.backend!r}.")
        dwdp_manager = DwdpManager(config=dwdp_config,
                                   dist=dist,
                                   mapping=mapping)
        dwdp_manager.__enter__()
        logger.info(f"Dwdp Manager initialized. Config: {dwdp_config}")

    # Standalone dense DWDP shards the dense weights over the attention-DP or
    # Ulysses CP group. Its manager is registered before the model is built so
    # the model captures it then; with expert DWDP, DwdpManager creates it.
    dense_dwdp_manager: Optional[DenseDwdpManager] = None
    if dense_mode is DenseMode.STANDALONE:
        dense_dwdp_manager = DenseDwdpManager(
            DenseMode.STANDALONE,
            mapping=mapping,
            config=DenseConfig.from_dwdp_config(dwdp_config))
        dense_dwdp_manager.__enter__()
        group = dense_group(mapping)
        if group is not None:
            logger.info(
                f"Dense DWDP manager initialized (standalone): {group.name} group "
                f"of {group.size} ranks")
        else:
            logger.info("Dense DWDP manager initialized (standalone)")

    _startup_timer.mark_initialization("configuration_and_distributed_init")
    mem_monitor = _ExecutorMemoryMonitor()

    # The first step of the decoder warmup needs flashinfer's sampling kernels.
    # Their nvcc build does not use the model, so it runs while the model loads.
    start_sampling_module_build()

    @contextmanager
    def allocation_scope(current_stage: ExecutorMemoryType):
        timing_name = {
            ExecutorMemoryType.INIT_KV_CACHE: "profiling_kv_cache_allocation",
            ExecutorMemoryType.INIT_EXTRA_RESOURCES:
            "profiling_executor_creation",
            ExecutorMemoryType.MODEL_EXTRA: "memory_profiling_and_capacity",
            ExecutorMemoryType.KV_CACHE: "final_kv_cache_allocation",
            ExecutorMemoryType.EXTRA_RESOURCES: "final_executor_creation",
        }.get(current_stage, current_stage.value)
        stage = current_stage.value
        metric_name = mem_monitor.creation_stage_metric_names[current_stage]
        with _startup_timer.phase(
                timing_name, metrics=creation_metrics,
                metric_name=metric_name), mem_monitor.observe_creation_stage(
                    current_stage):
            if not enable_sleep or stage.startswith("_no_capture"):
                yield
            else:
                restore_mode = sleep_config.restore_modes[current_stage]
                with virtual_memory_scope(stage, restore_mode) as memory_pool:
                    # Repeated stages can retain startup tensors from distinct
                    # pools; transfer every pool owner to executor teardown.
                    vm_pools.setdefault(stage, []).append(memory_pool)
                    yield

    with allocation_scope(ExecutorMemoryType.MODEL_ENGINE_MAIN):
        model_weights_memory_tag = None
        model_weights_restore_mode = None
        if enable_sleep:
            model_weights_memory_tag = ExecutorMemoryType.MODEL_WEIGHTS_MAIN
            model_weights_restore_mode = sleep_config.restore_modes[
                ExecutorMemoryType.MODEL_WEIGHTS_MAIN]

        model_engine = ModelEngine(
            model_path=checkpoint_dir,
            llm_args=llm_args,
            mapping=mapping,
            attn_runtime_features=attn_runtime_features,
            dist=dist,
            spec_config=spec_config,
            checkpoint_loader=checkpoint_loader,
            model_weights_memory_tag=model_weights_memory_tag,
            model_weights_restore_mode=model_weights_restore_mode,
            startup_timer=_startup_timer,
        )
        model_engine_slot[0] = model_engine

    # Model loading can disable reuse after runtime features were created.
    model_engine.attn_runtime_features.cache_reuse = (
        kv_cache_config.enable_block_reuse)

    calibrator = get_calibrator()
    layer_wise_benchmarks_config = llm_args.layer_wise_benchmarks_config
    calibrator.init(layer_wise_benchmarks_config.calibration_mode,
                    layer_wise_benchmarks_config.calibration_file_path,
                    layer_wise_benchmarks_config.calibration_layer_indices,
                    mapping=mapping,
                    dist=dist)
    calibrator.maybe_wrap_model(model_engine.model)

    # ModelEngine modifies these fields, update them
    model_engine_max_seq_len = model_engine.max_seq_len
    net_max_seq_len = model_engine_max_seq_len
    if not llm_args.disable_overlap_scheduler and spec_config is not None:
        model_engine_max_seq_len += spec_config.tokens_per_gen_step - 1

    if spec_config is not None:
        model_engine_max_seq_len += get_num_extra_kv_tokens(spec_config)
        model_engine_max_seq_len += spec_config.tokens_per_gen_step - 1

    _extend_full_attention_windows_for_spec_decode(
        kv_cache_config=kv_cache_config,
        spec_config=spec_config,
        net_max_seq_len=net_max_seq_len,
        model_engine_max_seq_len=model_engine_max_seq_len,
    )

    max_seq_len = model_engine_max_seq_len
    max_num_tokens = model_engine.max_num_tokens
    sparse_attention_config = model_engine.model.model_config.sparse_attention_config

    # Resolve this before cache reuse and cache manager selection consume it.
    resolve_cache_transceiver_config(cache_transceiver_config)

    if is_agg_helix(mapping, cache_transceiver_config):
        if not is_mla(model_engine.model.model_config.pretrained_config):
            raise NotImplementedError(
                "Aggregated Helix context parallelism supports MLA models only."
            )
        # The checkpoint can supply a sparse attention config that llm_args
        # does not carry.
        if getattr(sparse_attention_config, "algorithm", None) is not None:
            raise NotImplementedError(_AGG_HELIX_SPARSE_ERROR)

    config = model_engine.model.model_config.pretrained_config
    _validate_phi3_cache_window(model_engine.model, kv_cache_config,
                                net_max_seq_len)
    max_num_seq_slots = model_engine.max_num_seq_slots
    if is_mla(config):
        fp4_mla = uses_fp4_mla_attention(model_engine.model.model_config)
        if fp4_mla:
            tokens_per_block = FP4_MLA_TOKENS_PER_BLOCK
            kv_cache_config.tokens_per_block = tokens_per_block
            logger.info(
                f"Change tokens_per_block to: {tokens_per_block} for using FP4 MLA attention"
            )
        elif model_engine.model.model_config.enable_flash_mla:
            tokens_per_block = 64
            # Propagate the override back to kv_cache_config so any consumer
            # that later reads llm_args.kv_cache_config.tokens_per_block sees
            # the effective value. KvCacheConnectorScheduler subclasses
            # (LMCache, Dynamo KVBM) are instantiated further down via
            # scheduler_cls(llm_args) and size their block pools from
            # llm_args.kv_cache_config.tokens_per_block. Without this the
            # connector's block size desynced from the KVCacheManager's
            # actual tokens_per_block (user-set or default 32 vs. FlashMLA's
            # forced 64), producing a frozen cache_block_ids view to the
            # connector and silently-corrupted decode KV (#13320).
            kv_cache_config.tokens_per_block = tokens_per_block
            logger.info(
                f"Change tokens_per_block to: {tokens_per_block} for using FlashMLA"
            )

        sm_version = get_sm_version()
        if (kv_cache_config.enable_block_reuse and sm_version
                not in _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS):
            logger.warning("KV cache reuse for MLA can only be enabled on "
                           f"{_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS_STR}, "
                           f"disable enable_block_reuse for SM{sm_version}")
            kv_cache_config.enable_block_reuse = False
            model_engine.attn_runtime_features.cache_reuse = False

        kv_cache_quant_algo = model_engine.model.model_config.quant_config.kv_cache_quant_algo
        nvfp4_sparse_cache_reuse = (kv_cache_quant_algo == QuantAlgo.NVFP4
                                    and getattr(sparse_attention_config,
                                                "algorithm", None)
                                    in ("dsa", "deepseek_v4"))
        if kv_cache_config.enable_block_reuse and not (
                kv_cache_quant_algo is None or kv_cache_quant_algo
                == QuantAlgo.NO_QUANT or kv_cache_quant_algo == QuantAlgo.FP8
                or nvfp4_sparse_cache_reuse or fp4_mla):
            logger.warning(
                f"KV cache reuse for MLA can only be enabled without KV cache quantization, with FP8 quantization, "
                f"or with NVFP4 quantization on the DSA or DeepSeek-V4 sparse paths or FP4 MLA, "
                f"disable enable_block_reuse for KV cache quant algorithm: {kv_cache_quant_algo}"
            )
            kv_cache_config.enable_block_reuse = False
            model_engine.attn_runtime_features.cache_reuse = False
        if (enable_chunked_context and sm_version
                not in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS):
            logger.warning("Chunked Prefill for MLA can only be enabled on "
                           f"{_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS_STR}, "
                           f"disable enable_chunked_context for SM{sm_version}")
            enable_chunked_context = False
            model_engine.attn_runtime_features.chunked_prefill = False
        if fp4_mla and kv_cache_config.enable_block_reuse:
            fp4_mla_reuse_blocker = _fp4_mla_block_reuse_blocker(
                model_engine.model.model_config,
                enable_chunked_prefill=enable_chunked_context)
            if fp4_mla_reuse_blocker is not None:
                logger.warning("Disabling KV cache block reuse for FP4 MLA: "
                               f"{fp4_mla_reuse_blocker}.")
                kv_cache_config.enable_block_reuse = False
                model_engine.attn_runtime_features.cache_reuse = False

    if (kv_cache_config.enable_block_reuse
            and model_engine.model.model_config.is_encoder_decoder
            and getattr(model_engine.input_processor,
                        "requires_encoder_features", False)):
        # Both KV pools depend on encoder features, which have no token IDs
        # or input discriminator to safely key reuse between requests.
        logger.info(
            "Disabling block reuse for the self- and cross-KV caches: "
            "the encoder takes feature tensors, so requests carry no "
            "encoder tokens or input discriminator to key cache entries.")
        kv_cache_config.enable_block_reuse = False
        model_engine.attn_runtime_features.cache_reuse = False

    # A user-set budget also bounds the transfers where PyExecutor would
    # bypass the transfer window.
    transfer_budget_is_explicit = (
        cache_transceiver_config is not None
        and cache_transceiver_config.max_tokens_in_buffer is not None)

    # Set default value for cache_transceiver_config.max_tokens_in_buffer.
    # Placed after the FlashMLA tokens_per_block override and rounded up to a
    # tokens_per_block multiple: CacheTransBufferManager requires
    # max_tokens_in_buffer % tokens_per_block == 0 (cacheTransBuffer.cpp),
    # and net_max_seq_len is in general not aligned (e.g. max_seq_len plus a
    # non-power-of-two seq_len offset).
    if cache_transceiver_config and cache_transceiver_config.max_tokens_in_buffer is None:
        cache_transceiver_config.max_tokens_in_buffer = (
            (net_max_seq_len + tokens_per_block - 1) // tokens_per_block *
            tokens_per_block)

    if enable_chunked_context:
        chunk_unit_size = tokens_per_block
        max_attention_window = kv_cache_config.max_attention_window
        if max_attention_window and model_engine_max_seq_len > min(
                max_attention_window):
            # maxKvStepSizeInFmha = 256
            chunk_unit_size = max(256, chunk_unit_size)
            logger.info(
                f"ChunkUnitSize is set to {chunk_unit_size} as sliding window attention is used."
            )
        chunking_policy = (scheduler_config.context_chunking_policy if
                           scheduler_config.context_chunking_policy is not None
                           else ContextChunkingPolicy.FIRST_COME_FIRST_SERVED)
        assert chunk_unit_size is not None, "chunk_unit_size must be set"
        ctx_chunk_config: Tuple[StrEnum,
                                int] = (chunking_policy, chunk_unit_size)
    else:
        ctx_chunk_config = None

    if kv_cache_config.enable_block_reuse and declares_recurrent_state(
            model_engine.model.model_config):
        # Snapshot boundaries come from expect_snapshot_points.  The unit is
        # only used to align chunks shortened by the scheduling budget.
        ctx_chunk_config = _force_chunk_ctx_chunk_config(
            ctx_chunk_config, tokens_per_block,
            scheduler_config.context_chunking_policy,
            _RECURRENT_SNAPSHOT_REASON, "enable_block_reuse",
            "recurrent_snapshot")
    if is_mla(config):
        _validate_fp4_mla_chunk_unit(model_engine.model.model_config,
                                     ctx_chunk_config)

    guided_decoder: Optional[GuidedDecoder] = None
    capturable_guided_decoder: Optional[CapturableGuidedDecoder] = None
    if guided_decoding_config is not None:
        with allocation_scope(ExecutorMemoryType.GUIDED_DECODER):
            if mapping.is_last_pp_rank():
                kwargs = {
                    "guided_decoding_config": guided_decoding_config,
                    "max_num_sequences": max_num_seq_slots,
                    "vocab_size_padded": model_engine.model.vocab_size_padded,
                    "rank": mapping.rank,
                }
                kwargs["llguidance_tokenizer"] = _llguidance_tokenizer(
                    guided_decoding_config, tokenizer,
                    model_engine.model.vocab_size_padded)
                kwargs[
                    "llguidance_json_schema_lark"] = _llguidance_json_schema_lark(
                        guided_decoding_config, tokenizer,
                        llm_args.reasoning_parser)
                if spec_config is not None:
                    kwargs[
                        "max_num_draft_tokens"] = spec_config.tokens_per_gen_step - 1
                    # Heavy guided steps (DSpark's many rows per request) are built by the grammar
                    # library's native batch fill; every other mode builds serially.
                    kwargs["native_batch_fill"] = (
                        spec_config.spec_dec_mode.is_dspark())

                if spec_config is None or spec_config.spec_dec_mode.support_guided_decoder(
                ):
                    # GuidedDecoder is applicable to non-speculative decoding and drafter-based speculative decoding.
                    if llm_args.guided_decoding_rank_split:
                        raise ValueError(
                            "guided_decoding_rank_split is supported only with DSpark speculative decoding."
                        )
                    guided_decoder = GuidedDecoder(**kwargs)
                    model_engine.drop_greedy_only_outputs()
                elif spec_config.spec_dec_mode.support_capturable_guided_decoder(
                ):
                    # CapturableGuidedDecoder is applicable to one-model speculative decoding.
                    if llm_args.guided_decoding_rank_split:
                        if not spec_config.spec_dec_mode.is_dspark():
                            raise ValueError(
                                "guided_decoding_rank_split is supported only with DSpark speculative decoding."
                            )
                        if mapping.is_multi_node():
                            raise ValueError(
                                "guided_decoding_rank_split needs all tensor parallel ranks on one node."
                            )
                        kwargs["rank_split"] = (mapping.tp_rank,
                                                mapping.tp_size)
                    capturable_guided_decoder = CapturableGuidedDecoder(
                        **kwargs)
                    success = model_engine.set_guided_decoder(
                        capturable_guided_decoder)
                    if not success:
                        raise ValueError(
                            f"Failed to set guided decoder for speculative decoding mode: {spec_config.spec_dec_mode.name}."
                        )
                else:
                    raise ValueError(
                        f"Guided decoding is not supported for speculative decoding mode: {spec_config.spec_dec_mode.name}."
                    )

    with allocation_scope(ExecutorMemoryType.SAMPLER):
        sampler = instantiate_sampler(
            model_engine,
            llm_args,
            mapping,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            speculative_config=spec_config,
            max_num_sequences=max_num_seq_slots,
        )
        logger.info(f"Using Sampler: {type(sampler).__name__}")

    if store_host_donor is not None:
        # Join the startup registrations before the connector and the KV
        # cache measure host memory, so none of them sizes from memory the
        # donation is still taking.
        with _startup_timer.phase("store_host_donor_startup"):
            _fleet_vote(dist, store_host_donor.wait_startup)
            # Before the connector adopts its segment from the donor.
            _share_egm_stop(store_host_donor, dist)

    if kv_connector_config is not None:
        logger.info(
            f"Initializing kv connector with config: {kv_connector_config}")

        # Model loading has resolved "auto". Executor initialization checks
        # the actual manager too, since incompatible features can select V1.
        v2_selection = kv_cache_config.use_kv_cache_manager_v2

        # V1 registers a single pool. V2 checks its resolved layer groups
        # during executor initialization.
        max_attention_window = kv_cache_config.max_attention_window
        if (uses_vswa_kv_cache_layout(max_attention_window)
                and v2_selection is False):
            raise NotImplementedError(
                "KV connector is not supported with VSWA (Variable Sliding Window Attention) "
                "in this configuration. Use KVCacheManagerV2 with a connector "
                "that implements the per-layer-group APIs, or use a single attention window."
            )

        if mapping.enable_attention_dp and v2_selection is False:
            raise NotImplementedError(
                "KV connector attention data parallelism requires KVCacheManagerV2. "
                "Set kv_cache_config.use_kv_cache_manager_v2=True.")

        module = importlib.import_module(kv_connector_config.connector_module)
        worker_cls = getattr(module, kv_connector_config.connector_worker_class)
        scheduler_cls = getattr(module,
                                kv_connector_config.connector_scheduler_class)

        if mapping.enable_attention_dp:
            KvCacheConnectorManager.validate_attention_dp(
                worker_cls,
                scheduler_cls,
                pp_size=mapping.pp_size,
                cp_size=mapping.cp_size)

        # The speculation refusal runs after construction, because
        # `capacity_only` is a worker property.
        speculative_prefill_only = _connector_runs_speculative_prefill_only(
            spec_config, worker_cls, scheduler_cls, cache_transceiver_config,
            v2_selection)

        try:
            rank = tensorrt_llm.mpi_rank()
            # Some connector API implementations may need to establish out-of-band communication between the scheduler and workers.
            # In this case, the worker may be dependent on the scheduler, or vice-versa.
            # To deal with cases like this, we instantiate them both concurrently.
            with ThreadPoolExecutor(max_workers=2) as executor:
                connector_worker_task = executor.submit(worker_cls, llm_args)

                if scheduler_cls is not None and (rank == 0 or
                                                  mapping.enable_attention_dp):
                    connector_scheduler_task = executor.submit(
                        scheduler_cls, llm_args)
                    connector_scheduler = connector_scheduler_task.result()
                else:
                    connector_scheduler = None

                connector_worker = connector_worker_task.result()

            if (llm_args.kv_cache_compression_config is not None
                    or ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
                    in llm_args.extra_resource_managers):
                from ..kv_cache_compression.runtime import validate_connector
                try:
                    validate_connector(llm_args, connector_worker,
                                       speculative_prefill_only)
                except Exception:
                    connector_worker.shutdown()
                    raise

            forward_pass_callable = connector_worker.register_forward_pass_callable(
            )
            if forward_pass_callable:
                model_engine.register_forward_pass_callable(
                    forward_pass_callable)

            kv_connector_manager = KvCacheConnectorManager(
                connector_worker,
                connector_scheduler,
                enable_attention_dp=mapping.enable_attention_dp,
                context_only=kv_connector_config.context_only,
                speculative_prefill_only=speculative_prefill_only,
                # Read from the class, which every rank resolved above: under
                # tensor parallelism only rank 0 holds a scheduler instance.
                supports_admission_query=getattr(scheduler_cls,
                                                 "supports_admission_query",
                                                 False))
        except Exception as e:
            logger.error(f"Error instantiating connector: {e}")
            raise

        # Before KV cache estimation and warmup, which the executor's own
        # check follows.
        _validate_connector_admission_query(kv_connector_config.admission_query,
                                            kv_connector_manager, scheduler_cls,
                                            llm_args.disable_overlap_scheduler)

        _validate_speculative_connector(spec_config, v2_selection,
                                        speculative_prefill_only,
                                        kv_connector_manager)

        _validate_connector_kv_cache_manager(
            kv_connector_manager,
            enable_attention_dp=mapping.enable_attention_dp,
            speculative_prefill_only=speculative_prefill_only,
            max_beam_width=llm_args.max_beam_width,
            capacity_scheduler_policy=scheduler_config.
            capacity_scheduler_policy,
            use_kv_cache_manager_v2=v2_selection)

        if uses_connector(kv_connector_config, "mooncake-store"):
            # Imported here because `registry.py` leaves a connector package to
            # the importlib call above, off every other deployment's path.
            from .connectors.mooncake_store import settings as mooncake_settings

            # `BaseLLM.__init__` settles these for the usage report and the
            # ranks alike; this covers a caller that reached an executor
            # without the constructor, and a role it could not resolve. The KV
            # cache manager is built after this and reads the result.
            mooncake_settings.apply_connector_overrides(kv_cache_config,
                                                        kv_connector_manager)
    else:
        kv_connector_manager = None

    # A load balancer that moves weights (adaptive EPLB moves the MoE slot
    # planes into peer-mapped memory) does so before the KV cache is sized.
    # Its decode shapes are the token rows of the decoder's graph keys.
    if model_engine.moe_load_balancer is not None:
        spec = model_engine.spec_config
        schedule = spec.draft_len_schedule if spec is not None and spec.draft_len_schedule and \
            spec.spec_dec_mode.support_dynamic_draft_len() else None
        cutoff = spec.max_concurrency if spec is not None and \
            not spec.spec_dec_mode.use_one_engine() else None
        model_engine.moe_load_balancer.prepare_runtime(
            model_engine.model,
            decode_tokens=decode_tokens_per_forward(
                model_engine.decode_graph_token_rows, model_engine.batch_size,
                model_engine.max_num_tokens,
                1 + model_engine.original_max_total_draft_tokens, schedule,
                model_engine.max_beam_width, cutoff))

    resources = {}
    estimating_kv_cache = False
    kv_cache_creator = None
    # Whether DWDP was set up before the KV caches (below).
    dwdp_set_up = False

    # Create the execution stream for model forward operations
    # for proper synchronization with KVCacheTransferManager's onboard/offload operations.
    execution_stream = torch.cuda.Stream()
    logger.info(
        f"[create_py_executor] Created execution_stream: {execution_stream}")

    is_disagg = is_disagg_enabled(cache_transceiver_config)
    is_hybrid = declares_recurrent_state(model_engine.model.model_config)

    if is_disagg and is_hybrid:
        # NOTE: TRTLLM_USE_PY_MAMBA is an agg-mode-only override and has
        # no effect in disagg. The disagg manager choice is driven by
        # get_kv_cache_manager_cls and cache_transceiver_config.
        if os.environ.get("TRTLLM_USE_PY_MAMBA", "0") == "1":
            logger.warning(
                "TRTLLM_USE_PY_MAMBA is ignored in disaggregated serving; "
                "configure transceiver_runtime='PYTHON' with backend='NIXL' "
                "to select MixedMambaHybridCacheManager.")
        else:
            logger.info("Disaggregated serving with hybrid model detected. "
                        "Using the configured Mamba cache manager.")

    # Get draft config for one-engine speculative decoding if available
    draft_config = getattr(model_engine.model, 'draft_config', None)

    profile_sparse_decode = False
    if not skip_est and is_decode_only(sparse_attention_config):
        profile_sparse_decode = (
            spec_config is not None
            and spec_config.spec_dec_mode.is_mtp_eagle_one_model())
        skip_est = not profile_sparse_decode
        if skip_est:
            logger.info(
                "Skipping the dummy-prefill KV sizing pass on a decode-only worker."
            )

    kv_cache_creator = KvCacheCreator(
        model_engine=model_engine,
        mapping=mapping,
        net_max_seq_len=net_max_seq_len,
        kv_connector_manager=kv_connector_manager,
        max_num_tokens=max_num_tokens,
        max_beam_width=max_beam_width,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        llm_args=llm_args,
        speculative_config=spec_config,
        profiling_stage_data=profiling_stage_data,
        sparse_attention_config=sparse_attention_config,
        execution_stream=execution_stream,
        draft_config=draft_config,
        gen_preemption_headroom=getattr(model_engine, "gen_preemption_headroom",
                                        0),
        skip_est=skip_est,
        profile_sparse_decode=profile_sparse_decode,
        enable_cuda_graph=llm_args.cuda_graph_config is not None,
        is_disagg=is_disagg,
    )
    startup_cleanup.callback(kv_cache_creator.release_encoder_profile_output)

    if not skip_est:
        log_memory_usage("after loading weights")

    # Standalone dense DWDP runs before KV cache estimation/sizing so the
    # replicated dense weights it frees are available to both the temporary
    # estimation cache and any deferred weight allocations.
    if dense_dwdp_manager is not None and dwdp_manager is None:
        dense_dwdp_manager.setup(model_engine.model)
        dwdp_set_up = True
        if not skip_est:
            log_memory_usage("after dense DWDP setup")

    # Materialize any deferred weights before KV cache estimation/sizing and
    # before expert/attached DWDP setup so neither sees meta tensors or
    # under-counts model HBM.
    _load_deferred_weights(model_engine, enable_sleep)

    estimating_kv_cache = kv_cache_creator.try_prepare_estimation(
        encoder_profile_scope=functools.partial(allocation_scope,
                                                ExecutorMemoryType.MODEL_EXTRA))

    # Resources each executor owns are named for the final executor only.
    monitor_startup.set_sizing_pass(estimating_kv_cache)

    # Without the estimation, build_managers sizes the final KV cache from
    # the device memory free now, so expert/attached DWDP runs first.
    if not dwdp_set_up and not estimating_kv_cache and dwdp_manager is not None:
        dwdp_manager.setup(model_engine.model)
        dwdp_set_up = True

    with allocation_scope(ExecutorMemoryType.INIT_KV_CACHE if
                          estimating_kv_cache else ExecutorMemoryType.KV_CACHE):
        kv_cache_creator.build_managers(resources, estimating_kv_cache)

    # DWDP setup: MNNVL handle exchange + composite VA weight buffer +
    # weight manager + MoE backend fixup (single entry point). Dense DWDP is set
    # up there with expert DWDP; standalone dense DWDP was set up above.
    if not dwdp_set_up and dwdp_manager is not None:
        dwdp_manager.setup(model_engine.model)

    # Resource managers for speculative decoding
    # For user-specified drafters, use extra_resource_managers in PyTorchBackend config
    # to provide a resource manager if required.

    with allocation_scope(ExecutorMemoryType.SPEC_RESOURCES):
        spec_resource_manager = get_spec_resource_manager(model_engine)
    if spec_resource_manager is not None:
        resources[
            ResourceManagerType.SPEC_RESOURCE_MANAGER] = spec_resource_manager

    # Drafter for speculative decoding
    with allocation_scope(ExecutorMemoryType.DRAFTER):
        drafter = get_spec_drafter(model_engine,
                                   spec_resource_manager=spec_resource_manager)

    model_engine.set_warmup_purpose(
        "memory_profiling" if estimating_kv_cache else "final_executor")

    try:
        with allocation_scope(
                ExecutorMemoryType.INIT_EXTRA_RESOURCES
                if estimating_kv_cache else ExecutorMemoryType.EXTRA_RESOURCES):
            # Reclaim unreachable allocations before warmup.
            gc.collect()
            py_executor = create_py_executor_instance(
                dist=dist,
                resources=resources,
                mapping=mapping,
                llm_args=llm_args,
                ctx_chunk_config=_snapshot_ctx_chunk_config(
                    ctx_chunk_config,
                    resources.get(ResourceManagerType.KV_CACHE_MANAGER),
                    tokens_per_block, scheduler_config.context_chunking_policy),
                model_engine=model_engine,
                start_worker=False,
                sampler=sampler,
                drafter=drafter,
                guided_decoder=guided_decoder,
                capturable_guided_decoder=capturable_guided_decoder,
                lora_config=lora_config,
                garbage_collection_gen0_threshold=
                garbage_collection_gen0_threshold,
                kv_connector_manager=kv_connector_manager
                if not estimating_kv_cache else None,
                resource_governor_queue=resource_governor_queue,
                max_seq_len=net_max_seq_len,
                max_batch_size=max_batch_size,
                max_beam_width=max_beam_width,
                max_num_tokens=max_num_tokens,
                peft_cache_config=peft_cache_config,
                scheduler_config=scheduler_config,
                cache_transceiver_config=cache_transceiver_config,
                transfer_budget_is_explicit=transfer_budget_is_explicit,
                virtual_memory_pools=vm_pools
                if not estimating_kv_cache else None,
                execution_stream=execution_stream,
                # Without the KV-cache estimation the executor serves from its
                # construction: it gets the DWDP manager or the standalone dense
                # DWDP manager now, primes it and exits it at shutdown. With the
                # estimation only the serving phase gets it (rebind_resources
                # below), since release_resources() exits the managers the
                # executor holds.
                dwdp_manager=dwdp_manager if not estimating_kv_cache else None,
                dense_dwdp_manager=dense_dwdp_manager
                if not estimating_kv_cache else None,
                max_num_sequences=max_num_seq_slots,
            )

            # Originally, peft_cache_config might be mutated inside
            # create_py_executor_instance. Restore it here.
            peft_cache_config = py_executor.peft_cache_config
    except BaseException as error:
        # A failed warmup or capture leaves the donation with no owner that
        # would withdraw it before exit.
        if kv_cache_creator is not None:
            kv_cache_creator.close_remote_donor(error)
        # No executor took ownership of the initial binding.
        compression = resources.get(
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
        if isinstance(compression, KVCacheCompressionManager):
            from ..kv_cache_compression.runtime import \
                release_compression_manager
            release_compression_manager(compression)
        raise

    if estimating_kv_cache:
        reuse_kv_cache_manager = False
        try:
            assert kv_cache_creator is not None
            _move_model_engine_metrics(py_executor, model_engine, "initial")
            # Preserve profiling metrics across execution-state reinitialization.
            initial_model_engine_metrics = dict(py_executor.metrics)
            reuse_kv_cache_manager = bool(
                kv_cache_creator.can_reuse_kv_cache_manager_after_estimation(
                    resources, model_engine_max_seq_len))
            if mapping.world_size > 1:
                # Synchronize reuse eligibility across all ranks with logical AND
                # (e.g. PP ranks can disagree on local VSWA windows) so every rank
                # enters the same collective sequence.
                reuse_kv_cache_manager = bool(
                    dist.allreduce(int(reuse_kv_cache_manager),
                                   op=ReduceOp.MIN))
            with allocation_scope(ExecutorMemoryType.MODEL_EXTRA):
                if reuse_kv_cache_manager:
                    kv_cache_creator.configure_kv_cache_capacity(
                        py_executor, preserve_kv_cache_managers=True)
                else:
                    kv_cache_creator.configure_kv_cache_capacity(py_executor)

            with _startup_timer.phase("profiling_resource_teardown"):
                # Profiling has released graphs, registrations and non-KV
                # resource managers (plus KV managers unless expanded in place).
                if not reuse_kv_cache_manager:
                    kv_cache_creator.teardown_managers(resources)
                gc.collect()
                torch.cuda.empty_cache()
            monitor_startup.set_sizing_pass(False)

            with allocation_scope(ExecutorMemoryType.KV_CACHE):
                if reuse_kv_cache_manager:
                    if not kv_cache_creator.expand_managers(
                            resources, model_engine_max_seq_len):
                        # Expansion declined (for example GPU allocation
                        # granularity mismatch) or a tier resize was rejected;
                        # tear down and rebuild the final managers.
                        kv_cache_creator.teardown_managers(resources)
                        gc.collect()
                        torch.cuda.empty_cache()
                        kv_cache_creator._max_seq_len = model_engine_max_seq_len
                        kv_cache_creator.build_managers(resources, False)
                else:
                    # Before estimating KV cache size, a minimal KV cache has been allocated using
                    # create_kv_cache_manager above, which caps kv_cache_creator.max_seq_len. Restoring
                    # the original value before creating the final KV cache.
                    kv_cache_creator._max_seq_len = model_engine_max_seq_len
                    kv_cache_creator.build_managers(resources, False)

            model_engine.set_warmup_purpose("final_executor")

            with allocation_scope(ExecutorMemoryType.EXTRA_RESOURCES):

                # Reclaim detached profiling state before capturing final graphs.
                gc.collect()
                execution_resources = create_py_executor_resources(
                    dist=dist,
                    resources=resources,
                    mapping=mapping,
                    llm_args=llm_args,
                    ctx_chunk_config=_snapshot_ctx_chunk_config(
                        ctx_chunk_config,
                        resources.get(ResourceManagerType.KV_CACHE_MANAGER),
                        tokens_per_block,
                        scheduler_config.context_chunking_policy),
                    model_engine=model_engine,
                    lora_config=lora_config,
                    kv_connector_manager=kv_connector_manager,
                    max_seq_len=net_max_seq_len,
                    max_batch_size=max_batch_size,
                    max_beam_width=max_beam_width,
                    max_num_tokens=max_num_tokens,
                    peft_cache_config=peft_cache_config,
                    scheduler_config=scheduler_config,
                    cache_transceiver_config=cache_transceiver_config,
                    virtual_memory_pools=vm_pools,
                    execution_stream=execution_stream,
                    dwdp_manager=dwdp_manager,
                    dense_dwdp_manager=dense_dwdp_manager,
                    max_num_sequences=max_num_seq_slots,
                )
                py_executor.rebind_resources(execution_resources)
        except BaseException as error:
            # Also past the final build, whose target manager's shutdown would withdraw the donation unmarked.
            kv_cache_creator.close_remote_donor(error)
            try:
                if reuse_kv_cache_manager and py_executor.resource_manager is None:
                    kv_cache_creator.teardown_managers(resources)
            finally:
                py_executor.shutdown()
            raise

    if store_host_donor is not None and store_host_donor.hbm_lend is not None:
        # Before PyTorch's memory cap is set, so the cap counts the lent buffer.
        try:
            with _startup_timer.phase("store_hbm_lend"):
                _fleet_vote(dist, store_host_donor.lend_hbm)
        except BaseException:
            # The final executor already runs its connector; stop it.
            py_executor.shutdown()
            raise

    from .py_executor import _TORCH_MEM_FRACTION_LOCK
    with _TORCH_MEM_FRACTION_LOCK:
        torch_mem_fraction = _adjust_torch_mem_fraction(
            runtime_hooks_of(model_engine.model).torch_mem_safety_margin)
        if torch_mem_fraction is not None and isinstance(
                py_executor, PyExecutor):
            py_executor.register_torch_mem_fraction(torch_mem_fraction)

    # Attach the per-executor OOM borrower after startup/warmup and before
    # _start_worker() launches the serving worker thread so the worker sees the
    # borrower without a cross-thread publication race.
    kv_mgr = getattr(py_executor, "kv_cache_manager", None)
    if (isinstance(py_executor, PyExecutor)
            and isinstance(kv_mgr, KVCacheManagerV2)
            and kv_mgr.can_borrow_gpu_memory_for_oom()):
        py_executor._last_kv_pool_generation = kv_mgr.pool_generation
        py_executor._oom_kv_borrower = OomKvCacheBorrower(
            kv_mgr,
            device=torch.cuda.current_device()
            if torch.cuda.is_available() else None,
            on_memory_freed=py_executor.raise_torch_mem_fraction_by_bytes,
        )

    if mapping.rank == 0:
        logger.info(f"LLM Args:\n{llm_args}")

    # Only the final executor advertises ready publishers.
    events = getattr(llm_args.kv_cache_config, "kv_events_config", None)
    try:
        if (getattr(llm_args, "_openengine_discovery", None) is not None
                and events is not None and events.enable_kv_cache_events
                and events.publisher == "zmq"):
            from tensorrt_llm.grpc.openengine.node import \
                initialize_node_discovery
            initialize_node_discovery(py_executor)
        from tensorrt_llm.executor.checkpoint import checkpoint_enabled

        from .checkpoint import NativeCheckpoint
        if checkpoint_enabled(llm_args.env_overrides):
            py_executor.checkpoint = NativeCheckpoint(py_executor)
        if store_host_donor is not None:
            with _startup_timer.phase("store_host_donor_late"):
                _register_store_host_donor_late(py_executor, store_host_donor,
                                                dist)
        if start_worker:
            _start_worker(py_executor, store_host_donor, _startup_timer,
                          creation_metrics)
    except BaseException:
        if getattr(py_executor, "_openengine_node_server", None) is not None:
            py_executor._openengine_node_server.close()
        if isinstance(py_executor, PyExecutor):
            py_executor._oom_kv_borrower = None
            py_executor._release_torch_mem_fraction()
        raise

    py_executor.metrics.update(initial_model_engine_metrics)
    _move_model_engine_metrics(py_executor, model_engine, "final")

    return py_executor


def _describe(error: BaseException) -> str:
    """``Type: message`` of ``error`` and every cause behind it."""
    parts = []
    while error is not None and len(parts) < 5:
        parts.append(f"{type(error).__name__}: {error}")
        error = error.__cause__
    return " <- ".join(parts)


def _fleet_vote(dist: Distributed, step: Callable[[], None]) -> None:
    """Run ``step`` on every rank, then fail every rank if any rank failed."""
    error = None
    try:
        step()
    except BaseException as exc:  # noqa: BLE001 - re-raised after the vote
        # An interrupted rank still votes, or the other ranks would wait in
        # the allgather forever.
        error = exc
    failures = [
        failure for failure in dist.allgather(
            None if error is None else f"rank {dist.rank}: {_describe(error)}")
        if failure is not None
    ]
    if error is not None:
        raise error
    if failures:
        raise RuntimeError("store_host_donor failed on other ranks: " +
                           "; ".join(failures))


def _donor_environ(llm_args: TorchLlmArgs) -> Optional[dict]:
    """The environment the donor resolves its pool in, or None for the process's.

    A rank that an external launcher started finds the KV connector's client
    config in `mooncake_store.run_dir`, not in `MOONCAKE_CONFIG_PATH`. The
    donor reads the same file, so it checks the pool's protocol before it
    registers anything.
    """
    from .connectors.mooncake_store.config import (CONFIG_PATH_ENV, pool_config,
                                                   provisioned_config_path)
    if os.environ.get(CONFIG_PATH_ENV):
        return None
    pool = pool_config(llm_args)
    path = provisioned_config_path(pool.run_dir if pool is not None else None)
    return None if not path else {**os.environ, CONFIG_PATH_ENV: path}


def _connector_protocol(llm_args: TorchLlmArgs) -> Optional[str]:
    """The protocol this server's `mooncake-store` connector will use, if known.

    Resolved as the connector resolves it (`MooncakeStoreConnectorConfig.resolve`),
    from `MOONCAKE_CONFIG_PATH` or the config rendered into
    `mooncake_store.run_dir`, where an absent protocol means rdma. None when
    the server runs no such connector or its config cannot be read yet; the
    connector then reports that itself.
    """
    if not uses_connector(llm_args.kv_connector_config, "mooncake-store"):
        return None
    from .connectors.mooncake_store.config import MooncakeStoreConnectorConfig
    try:
        return MooncakeStoreConnectorConfig.resolve(llm_args).protocol
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        # Read before the startup vote: a config the connector cannot use is
        # reported by the connector, not here on one rank.
        return None


def _start_store_host_donor(
        config: Optional["StoreHostDonorConfig"],
        dist: Distributed,
        rank: int,
        environ: Optional[dict] = None,
        connector_protocol: Optional[str] = None) -> Optional[StoreHostDonor]:
    """Start the donor on every rank, or fail every rank before model loading.

    The vote runs only when the (rank-uniform) config is set, so executors
    without a donor make no extra collective. ``environ`` replaces the
    process environment for the donor; see `_donor_environ`.
    """
    if config is None:
        return None
    disabled = os.environ.get(DISABLE_ENV, "0") == "1"
    numa_nodes, detect_error = None, None
    node_rank, node_size, node_error = 0, 1, None
    if not mpi_disabled():
        try:
            # Split_type is a collective: every rank runs it here, even with
            # the kill switch set, before anything can send some ranks
            # straight to the vote.
            node_size = local_mpi_size()
            node_rank = local_mpi_comm().Get_rank() if node_size > 1 else 0
        except BaseException as exc:  # noqa: BLE001 - raised inside the vote
            node_error = exc
    if not disabled and not config.numa_nodes:
        try:
            numa_nodes = cpu_numa_nodes()
        except Exception as exc:  # noqa: BLE001 - raised inside the vote
            detect_error = exc
    # Every rank gathers, before anything that can fail: the kill switch and
    # the detected socket lists must agree, or ranks would take different
    # collective paths.
    peers = dist.allgather((platform.node(), numa_nodes, disabled))
    switch = {peer[2] for peer in peers}
    if switch == {True}:
        logger.warning(
            f"{DISABLE_ENV}=1 on every rank: store_host_donor is off")
        return None
    started = []

    def start():
        if len(switch) > 1:
            raise ValueError(
                f"store_host_donor: {DISABLE_ENV} differs across ranks; set it "
                "on all ranks or none")
        if detect_error is not None:
            raise detect_error
        if node_error is not None:
            raise node_error
        if mpi_disabled():
            # Without MPI the node-local rank is the CUDA device and the size
            # is not the node's worker count, so the NUMA shares could be
            # unowned or owned twice.
            raise ValueError(
                "store_host_donor needs MPI-launched workers to split each "
                "node's sizes; it is not supported with TLLM_DISABLE_MPI=1")
        reason = node_numa_disagreement([peer[:2] for peer in peers],
                                        platform.node())
        if reason is not None:
            raise ValueError(reason)
        # Rank and size from the same node-local communicator (taken above):
        # the GPU-modulo local rank disagrees with it when a node runs more
        # ranks than GPUs. Each server splits the sizes over its own ranks.
        donor = start_store_host_donor(config,
                                       rank=rank,
                                       local_rank=node_rank,
                                       local_size=node_size,
                                       numa_nodes=numa_nodes,
                                       environ=environ,
                                       connector_protocol=connector_protocol)
        owned = getattr(_construction_donors, "donors", None)
        if owned is not None and donor is not None:
            owned.append(donor)
        started.append(donor)

    _fleet_vote(dist, start)
    return started[0]


# Donors started by the executor construction running on this thread, so a
# failed construction retires exactly its own donor.
_construction_donors = threading.local()


def _retire_owned_donor(donor: StoreHostDonor) -> None:
    if active_donor() is donor:
        close_active_donor()
    else:
        donor.close()


def _register_store_host_donor_late(py_executor: PyExecutor,
                                    donor: StoreHostDonor,
                                    dist: Distributed) -> None:
    """Finish the donor once the final executor's warmup is done everywhere.

    The startup registrations were joined before KV sizing; joining again is
    a no-op whose vote holds every rank until all have finished warmup. Then
    (with no late delay) the late ones run, each step followed by a vote so
    that one rank's failure fails all ranks instead of leaving them in a
    collective. The GPU memory lend runs earlier, before PyTorch's memory cap.
    """
    py_executor.store_host_donor = donor
    _fleet_vote(dist, donor.wait_startup)
    _share_egm_stop(donor, dist)
    if donor.late_delay_seconds == 0:
        _fleet_vote(dist, donor.register_late)


def _share_egm_stop(donor: StoreHostDonor, dist: Distributed) -> None:
    """Stop EGM lending on every rank of a node where an uncharged segment stopped a rank.

    An uncharged segment stops lending only under an AUTO late size; with a
    fixed one it is logged and lending goes on, and nothing is shared.

    Ranks on one node lend from one memory budget, so a segment the job
    cgroup missed on any of them makes the accounting of all of them unsafe.
    Other stops stay on their rank. The
    ranks on a node also agree on the scope of the marker that carries a stop
    found later, during a late pass. A collective: every rank calls it, and
    it is a no-op off EGM.
    """
    if not getattr(donor, "egm", False):
        return
    host = platform.node()
    stops = dist.allgather((host, donor.egm_stop, donor.egm_scope_token))
    peers = [(stop, token) for node, stop, token in stops if node == host]
    # The first rank on the node names the scope, the same on every rank.
    donor.set_egm_scope(peers[0][1])
    if any(stop == "egm_uncharged" for stop, _ in peers):
        donor.stop_lending("egm_uncharged")


def _start_worker(py_executor: PyExecutor, donor: Optional[StoreHostDonor],
                  startup_timer: _StartupTimer, metrics: dict[str,
                                                              float]) -> None:
    """Start the executor loop, launching a delayed donor thread first.

    A donor thread that cannot start then fails construction before any
    executor loop runs, so the caller is not left with a running worker it
    has no executor to shut down.
    """
    if donor is not None and donor.late_delay_seconds > 0:
        donor.schedule_late()
    with startup_timer.phase("executor_start_worker",
                             metrics=metrics,
                             metric_name="worker_start_seconds"):
        py_executor.start_worker()


@functools.wraps(_create_py_executor_impl)
def create_py_executor(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None,
    tokenizer: Optional[TokenizerBase] = None,
    profiling_stage_data: Optional[dict] = None,
    resource_governor_queue=None,
    start_worker: bool = True,
) -> PyExecutor | ScheduledEncoderExecutor:
    """Create a PyExecutor and roll back a partially initialized runtime.

    On an error, the store host donor this construction started is retired,
    then a DWDP manager and a dense DWDP manager registered during the
    construction are exited, in that order; a donor or managers registered
    before it are left alone. Exiting the DWDP manager also exits the dense
    manager it registered, so the second rollback finds a standalone one only.
    """
    previous_dwdp_manager = get_global_dwdp_manager()
    previous_dense_manager = get_global_dense_dwdp_manager()
    # The memory monitor follows one executor per process, the first one
    # alive; the others are built and served without it.
    monitor_token = _begin_monitor(llm_args)
    model_engine_slot: list[Optional[ModelEngine]] = [None]
    owned_donors = []
    outer_donors = getattr(_construction_donors, "donors", None)
    _construction_donors.donors = owned_donors
    try:
        with monitor_providers.building_executor(
                monitor_token), _monitor_startup_scope(
                    monitor_token.monitored), monitor_executor_initialization(
                    ), _StartupTimer("executor_creation") as startup_timer:
            py_executor = _create_py_executor_impl(
                _startup_timer=startup_timer,
                _model_engine_slot=model_engine_slot,
                llm_args=llm_args,
                checkpoint_dir=checkpoint_dir,
                tokenizer=tokenizer,
                profiling_stage_data=profiling_stage_data,
                resource_governor_queue=resource_governor_queue,
                start_worker=start_worker,
            )
    except BaseException:
        monitor_providers.end_executor(monitor_token)
        monitor_startup.set_sizing_pass(False)
        # Retire only donors this construction started; any other active donor
        # belongs to another executor.
        for donor in owned_donors:
            _retire_owned_donor(donor)
        current_dwdp_manager = get_global_dwdp_manager()
        if (current_dwdp_manager is not None
                and current_dwdp_manager is not previous_dwdp_manager):
            try:
                current_dwdp_manager.__exit__(None, None, None)
            except BaseException:
                logger.error(
                    "Failed to roll back DWDP after PyExecutor construction error\n"
                    f"{traceback.format_exc()}")
        current_dense_manager = get_global_dense_dwdp_manager()
        if (current_dense_manager is not None
                and current_dense_manager is not previous_dense_manager):
            try:
                current_dense_manager.__exit__(None, None, None)
            except BaseException:
                logger.error(
                    "Failed to roll back dense DWDP after PyExecutor construction "
                    f"error\n{traceback.format_exc()}")
        try:
            _release_host_resident_weights(model_engine_slot[0])
        except BaseException:
            logger.error(
                "Failed to release host-resident weights after PyExecutor "
                f"construction error\n{traceback.format_exc()}")
        raise
    finally:
        _construction_donors.donors = outer_donors
    py_executor._memory_monitor_token = monitor_token
    if monitor_token.monitored:
        # Armed only once startup is over: KV sizing, warmup and graph
        # capture run allocations into the wall on purpose and catch the
        # error. The executor releases it at shutdown, through
        # end_executor; reports describe its device, the current one, which
        # every executor type takes as its own when it is built.
        monitor_triggers.install_oom_reporter(
            device=torch.cuda.current_device(),
            owner=monitor_token,
            world_size=llm_args.parallel_config.world_size)
    # Classify the pools startup created now, in every mode, rather than
    # inside the first report: that may be an OOM report on the executor
    # thread, or a report request answered next to the serving loop.
    monitor_pools.prime()
    return py_executor


def _release_host_resident_weights(model_engine: Optional[ModelEngine]) -> None:
    """Release now what the built model keeps in host memory outside PyTorch's
    allocator: the construction error's traceback keeps the model alive."""
    if model_engine is None:
        return
    releases = [
        module.release_host_resident_weights
        for module in model_engine.model.modules()
        if hasattr(module, "release_host_resident_weights")
    ]
    if releases and torch.cuda.is_available():
        torch.cuda.synchronize()  # The failed step may have queued reads.
    for release in releases:
        release()


def _begin_monitor(llm_args: TorchLlmArgs) -> "monitor_providers.ExecutorToken":
    """Register the executor about to be built with the memory monitor.

    The monitor follows the first executor alive in the process. For it,
    ``memory_monitor_config`` is applied, with the environment's overrides
    ``TorchLlmArgs`` folded in already, and a rank filter that selects none
    of the job's ranks is ignored before startup is recorded, so it does not
    turn the record off. Any other executor leaves the monitor's settings as
    they are.
    """
    monitor_settings.configure(llm_args.memory_monitor_config,
                               read_environment=False,
                               world_size=llm_args.parallel_config.world_size)
    return monitor_providers.begin_executor()


@contextmanager
def _monitor_startup_scope(monitored: bool):
    """The memory monitor's view of an executor being built.

    For the monitored executor: serving OOM reporting is suspended while
    creation runs intentional sizing/warmup probes, ``startup_snapshot_window``
    retains fault-time allocator snapshots on the construction thread and
    publishes only if the escaping error matches, and ``startup_window``
    records startup tags and live-block Python stacks in full mode. Any other
    executor leaves the monitor alone: it records nothing (the monitor drops
    what it registers), and the monitored executor's OOMs are still reported
    while it is built.
    """
    if monitored:
        with monitor_triggers.suspend_reporting(
        ), monitor_triggers.startup_snapshot_window(
        ), monitor_tagging.startup_window():
            yield
    else:
        with monitor_startup.recording_paused():
            yield
