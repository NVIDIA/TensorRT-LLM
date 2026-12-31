# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from os import getenv
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Literal,
                    NamedTuple, Optional)

if TYPE_CHECKING:
    import torch

    from ..pyexecutor.kv_cache.memory_lifecycle import MemoryRegionParticipant
    from .profiler import KvTransferProfiler, _SendObserver

import tensorrt_llm
from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation import kv_transfer_hooks as kv_hooks
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.bindings import WorldConfig
from tensorrt_llm.llmapi.llm_args import (_CACHE_TRANSCEIVER_BACKEND_ENV_VARS,
                                          CacheTransceiverConfig)
from tensorrt_llm.mapping import Mapping

from ..pyexecutor.config_utils import resolve_cache_transceiver_config
from ..pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ..pyexecutor.kv_cache.mamba_cache_manager import (
    BaseMambaCacheManager, CppMambaHybridCacheManager, MambaCacheManager,
    MambaHybridCacheManagerV2, MixedMambaHybridCacheManager)
from ..pyexecutor.llm_request import LlmRequest
from ..pyexecutor.resource_manager import KVCacheManager
from .orchestration.cancellation import ReceiveCancellation

CacheTransceiverCpp = tensorrt_llm.bindings.internal.batch_manager.CacheTransceiver
AttentionTypeCpp = tensorrt_llm.bindings.internal.batch_manager.AttentionType
CacheTransBufferManagerCpp = tensorrt_llm.bindings.internal.batch_manager.CacheTransBufferManager
BackendTypeCpp = tensorrt_llm.bindings.executor.CacheTransceiverBackendType

_DISAGG_INFLIGHT_CANCEL_ENABLED_ENV = "TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL"
_KV_LIFECYCLE_ENFORCEMENT_ENV = "TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT"
_NIXL_KVCACHE_BACKEND_ENV = "TRTLLM_NIXL_KVCACHE_BACKEND"
_DISABLE_KV_CACHE_TRANSFER_OVERLAP_ENV = "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP"
_DISAGG_LAYERWISE_ENV = "TRTLLM_DISAGG_LAYERWISE"
_TRY_ZCOPY_FOR_KV_CACHE_TRANSFER_ENV = "TRTLLM_TRY_ZCOPY_FOR_KVCACHE_TRANSFER"
_SUPPORTED_INFLIGHT_CANCEL_NIXL_BACKEND = "UCX"
_disagg_inflight_cancel_enabled_cache: Optional[bool] = None


def is_gen_only_no_context_benchmark() -> bool:
    """Whether the ``gen_only_no_context`` benchmark skips KV transfer."""
    return getenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") == "1"


def is_disagg_inflight_cancel_enabled() -> bool:
    """Return whether disaggregated in-flight KV transfer cancellation is enabled."""
    global _disagg_inflight_cancel_enabled_cache
    if _disagg_inflight_cancel_enabled_cache is None:
        _disagg_inflight_cancel_enabled_cache = (getenv(
            _DISAGG_INFLIGHT_CANCEL_ENABLED_ENV, "0") == "1")
        if _disagg_inflight_cancel_enabled_cache:
            logger.warning(
                f"{_DISAGG_INFLIGHT_CANCEL_ENABLED_ENV}=1: disagg KV "
                "transfer in-flight cancellation was requested. It is active "
                "only for cache transceivers that advertise support.")
    return _disagg_inflight_cancel_enabled_cache


def _is_disagg_inflight_cancel_config_supported(
        cache_transceiver_config: CacheTransceiverConfig) -> bool:
    runtime = cache_transceiver_config.transceiver_runtime or "CPP"
    nixl_backend = getenv(_NIXL_KVCACHE_BACKEND_ENV,
                          _SUPPORTED_INFLIGHT_CANCEL_NIXL_BACKEND)
    return (runtime == "CPP" and cache_transceiver_config.backend == "NIXL"
            and nixl_backend == _SUPPORTED_INFLIGHT_CANCEL_NIXL_BACKEND
            and cache_transceiver_config.kv_transfer_timeout_ms is not None
            and getenv(_DISABLE_KV_CACHE_TRANSFER_OVERLAP_ENV) != "1"
            and getenv(_DISAGG_LAYERWISE_ENV) != "1"
            and getenv(_TRY_ZCOPY_FOR_KV_CACHE_TRANSFER_ENV) != "1")


def _validate_disagg_inflight_cancel_config(
        cache_transceiver_config: CacheTransceiverConfig) -> None:
    if not is_disagg_inflight_cancel_enabled():
        return

    enabled_backend_env_vars = [
        env_name for env_name, _ in _CACHE_TRANSCEIVER_BACKEND_ENV_VARS
        if getenv(env_name) == "1"
    ]
    if (cache_transceiver_config.backend == "DEFAULT"
            and len(enabled_backend_env_vars) > 1):
        raise ValueError(
            f"{_DISAGG_INFLIGHT_CANCEL_ENABLED_ENV}=1 requires an "
            "unambiguous cache transceiver backend, but multiple legacy "
            f"backend selectors are enabled: {enabled_backend_env_vars}.")

    if _is_disagg_inflight_cancel_config_supported(cache_transceiver_config):
        return

    runtime = cache_transceiver_config.transceiver_runtime or "CPP"
    nixl_backend = getenv(_NIXL_KVCACHE_BACKEND_ENV,
                          _SUPPORTED_INFLIGHT_CANCEL_NIXL_BACKEND)
    disable_overlap = getenv(_DISABLE_KV_CACHE_TRANSFER_OVERLAP_ENV)
    layerwise = getenv(_DISAGG_LAYERWISE_ENV)
    try_zcopy = getenv(_TRY_ZCOPY_FOR_KV_CACHE_TRANSFER_ENV)
    raise ValueError(
        f"{_DISAGG_INFLIGHT_CANCEL_ENABLED_ENV}=1 is experimental and "
        "currently supported only with transceiver_runtime='CPP', "
        "backend='NIXL', the UCX NIXL backend, a finite "
        "kv_transfer_timeout_ms, asynchronous non-layer-wise transfer, and "
        "zero-copy disabled; got "
        f"transceiver_runtime={runtime!r}, "
        f"backend={cache_transceiver_config.backend!r}, "
        f"resolved_nixl_backend={nixl_backend!r}, "
        f"kv_transfer_timeout_ms={cache_transceiver_config.kv_transfer_timeout_ms!r}, "
        f"disable_transfer_overlap={disable_overlap!r}, "
        f"layerwise={layerwise!r}, try_zcopy={try_zcopy!r}.")


def mapping_to_world_config(mapping: Mapping) -> WorldConfig:
    return WorldConfig(tensor_parallelism=mapping.tp_size,
                       pipeline_parallelism=mapping.pp_size,
                       context_parallelism=mapping.cp_size,
                       rank=mapping.rank,
                       gpus_per_node=mapping.gpus_per_node,
                       device_ids=None,
                       enable_attention_dp=mapping.enable_attention_dp)


def validate_transfer_mapping(mapping: Mapping) -> None:
    """Check the cache layout before the C++ transceiver registers its pools.

    Args:
        mapping: Parallel layout of the local cache.
    """
    if mapping.cp_size == 1:
        return
    # The C++ transceiver interprets CP ranks as Helix page owners. Ulysses splits heads.
    if not mapping.has_cp_helix():
        raise ValueError(
            f"Unsupported context parallelism for KV transfer "
            f"(cp_size={mapping.cp_size}, cp_type={mapping.cp_config.get('cp_type')}). "
            "Transfer supports only cp_size == 1 or helix CP.")
    # The peer treats recurrent state as replicated when attention DP uses
    # multiple TP ranks. It cannot identify a shard within the local CP group.
    if (mapping.enable_attention_dp and mapping.tp_size > 1
            and mapping.helix_adp_local_tp):
        raise ValueError(
            "Helix KV transfer does not support helix_adp_local_tp=True "
            "with attention DP and tp_size > 1.")


def create_kv_cache_transceiver(
    mapping: Mapping,
    dist: Distributed,
    kv_cache_manager: KVCacheManager | KVCacheManagerV2,
    attention_type: AttentionTypeCpp,
    cache_transceiver_config: CacheTransceiverConfig,
    mamba_cache_manager: Optional[BaseMambaCacheManager] = None
) -> Optional["KvCacheTransceiver"]:
    """Construct the configured KV resource owner and optional profiling
    wrapper.

    Args:
        mapping: Rank and parallelism layout for the transceiver.
        dist: Distributed operations used during setup and transfers.
        kv_cache_manager: KV cache pools whose blocks are transferred.
        attention_type: Attention type enum used only by the C++ runtime.
        cache_transceiver_config: Runtime, transport, and transfer settings.
        mamba_cache_manager: Optional state-cache manager for hybrid models.

    Returns:
        The selected transceiver, or None when transfers are disabled.
    """
    resolve_cache_transceiver_config(cache_transceiver_config)
    lifecycle_policy = getenv(_KV_LIFECYCLE_ENFORCEMENT_ENV)
    bypasses_python = (cache_transceiver_config is None
                       or cache_transceiver_config.backend is None or
                       cache_transceiver_config.transceiver_runtime != "PYTHON")
    # Python ranks report policy errors through their startup collective.
    if bypasses_python:
        if (cache_transceiver_config is not None
                and cache_transceiver_config.enable_kv_sleep):
            raise ValueError("enable_kv_sleep requires Python NIXL")
        if lifecycle_policy not in (None, "0", "1"):
            raise ValueError(f"{_KV_LIFECYCLE_ENFORCEMENT_ENV} must be 0 or 1")
        if lifecycle_policy == "1":
            raise ValueError(
                f"{_KV_LIFECYCLE_ENFORCEMENT_ENV}=1 requires an enabled Python/NIXL "
                "transceiver; disabled and C++ transceivers do not support this policy"
            )
    if cache_transceiver_config is None or cache_transceiver_config.backend is None:
        logger.info("cache_transceiver is disabled")
        return None

    if (cache_transceiver_config.transceiver_runtime != "PYTHON"
            and isinstance(mamba_cache_manager, MixedMambaHybridCacheManager)):
        raise ValueError(
            "MixedMambaHybridCacheManager requires the Python transceiver "
            "runtime in disaggregated serving.")

    # Runs while backend may still be "DEFAULT", which it rejects as ambiguous.
    _validate_disagg_inflight_cancel_config(cache_transceiver_config)

    if cache_transceiver_config.backend == "DEFAULT":
        # When cache_transceiver_config.backend is not set, fallback to env_vars settings
        # NIXL is the default backend for non hybrid models
        backend, env_var = cache_transceiver_config._resolve_default_backend()
        if env_var is not None:
            logger.warning(
                f"{env_var}=1 is set, but it's recommended to set cache_transceiver_config.backend in yaml config"
            )
        cache_transceiver_config.backend = backend

    if cache_transceiver_config.backend == "MPI":
        logger.warning(
            "MPI CacheTransceiver is deprecated, UCX or NIXL is recommended")
    elif cache_transceiver_config.backend == "UCX":
        logger.info(
            "Using UCX kv-cache transceiver. If your devices are not in the same domain, please consider setting "
            "UCX_CUDA_IPC_ENABLE_MNNVL=n, UCX_RNDV_SCHEME=put_zcopy and/or unset UCX_NET_DEVICES upon server "
            "hangs or lower-than-expected performance.")

    # Select transceiver implementation based on transceiver_runtime.
    # transceiver_runtime == None or "CPP" -> use C++ transceiver.
    # transceiver_runtime == "PYTHON" -> use Python transceiver (default).
    #
    # CacheTransceiverCpp requires the BaseKVCacheManager binding from V1.
    # The native V2 manager uses the Python transceiver with NIXL.
    uses_v2_manager = (isinstance(kv_cache_manager, KVCacheManagerV2)
                       or isinstance(mamba_cache_manager,
                                     MambaHybridCacheManagerV2))
    use_python_transceiver = (
        cache_transceiver_config.transceiver_runtime == "PYTHON")

    if uses_v2_manager and not use_python_transceiver:
        raise ValueError(
            "KV cache manager V2 requires transceiver_runtime='PYTHON' "
            "with backend='NIXL'; it cannot use the C++ transceiver. "
            "To use the C++ transceiver, set "
            "kv_cache_config.use_kv_cache_manager_v2=False for a model "
            "that supports V1.")

    if use_python_transceiver:
        if isinstance(mamba_cache_manager, CppMambaHybridCacheManager):
            raise ValueError(
                "transceiver_runtime='PYTHON' cannot drive "
                "CppMambaHybridCacheManager (C++ pool backed). Use "
                "transceiver_runtime='CPP' with "
                "kv_cache_config.use_kv_cache_manager_v2=False, or select "
                "the V2 manager "
                "with use_kv_cache_manager_v2=True.")
        # DEFAULT has already been resolved above, so Python must see NIXL.
        if cache_transceiver_config.backend != "NIXL":
            raise ValueError(
                f"Python transceiver currently only supports the NIXL backend, "
                f"got {cache_transceiver_config.backend}. "
                "Please use transceiver_runtime='CPP' with "
                "kv_cache_config.use_kv_cache_manager_v2=False for MPI, UCX, "
                "or MOONCAKE backends, with a model that supports V1.")
        if (not isinstance(kv_cache_manager, KVCacheManagerV2) or
            (mamba_cache_manager is not None and
             not isinstance(mamba_cache_manager, MambaHybridCacheManagerV2))):
            raise ValueError(
                "KvCacheTransceiverV2 does not support KV cache manager V1. "
                f"Selected managers: KV={type(kv_cache_manager).__name__}, "
                f"Mamba={type(mamba_cache_manager).__name__}. "
                "Use a compatible KVCacheManagerV2 configuration for "
                "transceiver_runtime='PYTHON'; enabling "
                "use_kv_cache_manager_v2=True does not override incompatible "
                "model features. To use V1, select transceiver_runtime='CPP' "
                "with use_kv_cache_manager_v2=False for a model that supports V1."
            )
        from tensorrt_llm._torch.disaggregation.transceiver import \
            KvCacheTransceiverV2
        logger.info("Using KvCacheTransceiverV2")
        # MambaHybridCacheManagerV2 contains both the KV and Mamba pools.
        transceiver = KvCacheTransceiverV2(mapping, dist, kv_cache_manager,
                                           cache_transceiver_config)

    else:
        # Explicit legacy runtime: transceiver_runtime is None or "CPP".
        transceiver = BindKvCacheTransceiver(mapping, dist, kv_cache_manager,
                                             attention_type,
                                             cache_transceiver_config,
                                             mamba_cache_manager)

    return _maybe_profile_kv_cache_transceiver(transceiver,
                                               cache_transceiver_config.backend,
                                               mapping)


def _maybe_profile_kv_cache_transceiver(
        transceiver: "KvCacheTransceiver", backend: str,
        mapping: Mapping) -> "KvCacheTransceiver":
    """Enable observation on the selected owner and preserve its identity."""
    from tensorrt_llm._profiler import custom_region_enabled

    if custom_region_enabled("kv") and transceiver._kv_profiler is None:
        from .profiler import KvTransferProfiler

        transceiver._kv_profiler = KvTransferProfiler(transceiver, backend,
                                                      mapping.rank)
    return transceiver


TransferTerminalOutcome = Literal["complete", "failed", "cancelled"]


class _CtxTransferStatusFields(NamedTuple):
    completed_request_ids: List[int]
    error_request_ids: List[int]


class CtxTransferStatus(_CtxTransferStatusFields):
    """Settled context transfers with the legacy two-item tuple layout.

    Physically settled cancellations carry separate metadata. Owned sends
    can also appear in the error IDs for existing cleanup callers.
    """

    cancelled_request_ids: tuple[int, ...] = ()
    backend_failed_request_ids: tuple[int, ...] = ()

    def __new__(
        cls,
        completed_request_ids: List[int],
        error_request_ids: List[int],
        cancelled_request_ids: tuple[int, ...] = (),
        backend_failed_request_ids: tuple[int, ...] = (),
    ) -> "CtxTransferStatus":
        status = super().__new__(cls, completed_request_ids, error_request_ids)
        if cancelled_request_ids:
            status.cancelled_request_ids = cancelled_request_ids
        if backend_failed_request_ids:
            status.backend_failed_request_ids = backend_failed_request_ids
        return status


class _GenTransferStatusFields(NamedTuple):
    """Typed result of ``KvCacheTransceiver.check_gen_transfer_status``.

    Unpacks positionally as ``(completed_request_ids, error_request_ids,
    cancelled_requests)`` for backward compatibility; prefer named field
    access in new code.

    The C++ transceiver runtime reports receive outcomes exclusively through
    request-state mutation, so its lists are always empty; only the Python
    (V2) runtime populates them.
    """
    # Requests whose KV receive settled successfully during this call.
    completed_request_ids: List[int]
    # Requests whose KV receive failed during this call.
    error_request_ids: List[int]
    # Requests whose receive session was cancelled (locally via
    # ``cancel_request`` or by a remote CANCEL message). Their sessions are
    # closed; the caller decides the final request state, distinguishing
    # user cancellation from remote-initiated cancellation.
    cancelled_requests: List[LlmRequest]


class GenTransferStatus(_GenTransferStatusFields):
    """Settled generation transfers with independent backend failure evidence."""

    backend_failed_request_ids: tuple[int, ...] = ()

    def __new__(
        cls,
        completed_request_ids: List[int],
        error_request_ids: List[int],
        cancelled_requests: List[LlmRequest],
        backend_failed_request_ids: tuple[int, ...] = (),
    ) -> "GenTransferStatus":
        status = super().__new__(cls, completed_request_ids, error_request_ids,
                                 cancelled_requests)
        if backend_failed_request_ids:
            status.backend_failed_request_ids = backend_failed_request_ids
        return status


class KvCacheTransceiver(ABC):
    """Contract for moving KV cache between disaggregated instances.

    Implementations: ``BindKvCacheTransceiver`` (C++ runtime) and
    ``KvCacheTransceiverV2`` (Python/NIXL runtime). The executor must not
    depend on which one it holds beyond this interface.

    Rank symmetry: ``check_context_transfer_status`` and
    ``check_gen_transfer_status`` participate in intra-instance consensus
    collectives so that all ranks agree on per-request outcomes. Every rank
    of an instance must call them the same number of times with the same
    arguments per iteration; divergence can deadlock the instance.

    Request ids in results use the local domain returned by
    ``status_request_id``: C++ tracks ``request_id`` and V2 tracks the local
    disaggregated unique id.
    """

    # KV-transfer timeout budget in milliseconds, taken from
    # CacheTransceiverConfig. None means no timeout is enforced: transfers
    # may remain in flight indefinitely and the executor skips its
    # timeout/cancellation sweeps. Implementations must set this attribute.
    kv_transfer_timeout_ms: Optional[int]
    sleep_participant: Optional["MemoryRegionParticipant"] = None

    def gen_poll_idle(self) -> bool:
        """Return true only when all receive ranks agreed that polling can wait."""
        return False

    @property
    def pipeline_transfer_enabled(self) -> bool:
        """Whether pipelined prefill-transfer is enabled."""
        return False

    def has_inflight_transfer(self, req: LlmRequest) -> bool:
        """Whether this transceiver still owns transfer resources for req.

        Independent of ``LlmRequestState``: with pipelined transfer a chunk can
        be in flight while the request is still in its context-compute phase.
        True means the request's KV pages may be read by the fabric and must
        not be released.
        """
        return False

    def has_retired_send_session(self, req: LlmRequest) -> bool:
        """Whether the send session closed before its final slice."""
        return False

    def has_cancelling_gen_pages(self) -> bool:
        """Whether a receive cancellation still holds a rank-local KV allocation."""
        return False

    def status_request_id(self, req: LlmRequest) -> int:
        """Return the request ID this runtime includes in status results."""
        return req.request_id

    def transfer_resource_ownership(self, req: LlmRequest) -> bool | None:
        """Observe admission without changing resource ownership.

        Returns True/False only when the implementation can authoritatively
        determine whether it owns resources for req. None means unknown,
        unlike the compatibility default of ``has_inflight_transfer``.
        """
        return None

    def is_transfer_continuation(self,
                                 req: LlmRequest,
                                 *,
                                 send: bool,
                                 synchronous: bool = False) -> bool:
        """Whether a submission shares an already admitted transfer."""
        return False

    _kv_profiler: Optional["KvTransferProfiler"] = None

    # Only a selected profiler with tracked sends needs retirement callbacks.
    _send_observer: Optional["_SendObserver"] = None

    @property
    def receive_completion_uses_request_state(self) -> bool:
        """Whether receive outcomes require observing request-state mutation."""
        return False

    @property
    def consumes_transfer_buffer(self) -> bool:
        """Return whether this runtime consumes the C++ CacheTransBuffer budget."""
        return True

    @property
    def reads_unique_tokens(self) -> bool:
        """Return whether this runtime reads a request's unique tokens (its block-reuse key)."""
        return True

    @abstractmethod
    def respond_and_send_async(self, req: LlmRequest) -> None:
        """Start sending ``req``'s KV cache to the requesting instance.

        Non-blocking. Postcondition: ``req.state`` is
        ``DISAGG_CONTEXT_TRANS_IN_PROGRESS``. Completion, failure, or
        cancellation is reported by later
        ``check_context_transfer_status`` calls.
        """
        raise NotImplementedError

    @abstractmethod
    def request_and_receive_sync(self, req: LlmRequest) -> None:
        """Receive ``req``'s KV cache, blocking until the transfer settles.

        Postcondition: ``req.state`` is
        ``DISAGG_GENERATION_TRANS_COMPLETE`` on success or
        ``DISAGG_TRANS_ERROR`` on failure.
        """
        raise NotImplementedError

    @kv_hooks.reap
    def reap_sync_receives(self) -> bool:
        """Retire deferred synchronous receives locally and report any progress."""
        return False

    @abstractmethod
    def request_and_receive_async(self, req: LlmRequest) -> None:
        """Start receiving ``req``'s KV cache without blocking.

        Postcondition: ``req.state`` is
        ``DISAGG_GENERATION_TRANS_IN_PROGRESS``. Completion, failure, or
        cancellation is reported by later ``check_gen_transfer_status``
        calls.
        """
        raise NotImplementedError

    @abstractmethod
    def check_context_transfer_status(
            self,
            at_least_request_num: Optional[int],
            mark_complete: bool = False) -> CtxTransferStatus:
        """Poll send-side transfers and reap the ones that settled.

        Args:
            at_least_request_num: None enters the implementation's
                blocking mode, whose semantics are runtime-specific and
                NOT portable:

                * C++ runtime: blocks until every in-flight send
                  completes — potentially unboundedly, since the
                  transfer timeout is observe-only on this path — and
                  rejects None outright while in-flight cancellation is
                  enabled (a finite poll is required).
                * Python (V2) runtime: a blocking wait bounded by the
                  session transfer timeout; transfers may still be
                  pending on return, so draining requires re-polling.

                Runtime-independent callers (e.g. drain loops) must use
                a finite int in an explicit loop instead: 0 is a
                non-blocking sweep; N > 0 additionally waits for sends
                to settle, bounded by
                ``kv_transfer_sender_future_timeout_ms`` — the C++
                runtime waits it once per still-pending selected
                transfer (so a single call may wait it several times),
                the Python (V2) runtime once per call — and may still
                report fewer than N when the bound expires.
            mark_complete: When True, transition requests whose send
                completed to ``DISAGG_CONTEXT_COMPLETE`` before returning;
                when False, that transition is the caller's responsibility.

        Cancelled sends are not reported as a distinct category:
        implementations close them internally and the caller tracks
        cancellation through its own bookkeeping.

        Participates in rank-consensus collectives; see the class docstring
        for the symmetry requirement.
        """
        raise NotImplementedError

    @abstractmethod
    def check_gen_transfer_status(
            self, at_least_request_num: Optional[int]) -> GenTransferStatus:
        """Poll receive-side transfers and reap the ones that settled.

        ``at_least_request_num`` follows the same runtime-specific
        blocking / bounded-polling semantics as
        ``check_context_transfer_status``, except that on this receive
        side both runtimes bound N > 0 local readiness polling by
        ``kv_transfer_poll_interval_ms``, applied as a single deadline
        per call (unlike the C++ context path); the rank-consensus
        collectives that follow are outside that local wait bound.
        Postconditions: requests whose
        receive completed are transitioned to
        ``DISAGG_GENERATION_TRANS_COMPLETE`` and failed ones to
        ``DISAGG_TRANS_ERROR``; cancelled sessions are closed and their
        requests returned in ``cancelled_requests`` with the state left for
        the caller to decide. ``cancelled_requests`` is populated only by
        the Python (V2) runtime — the C++ runtime reports every outcome,
        cancellation included, through request-state mutation (see
        ``GenTransferStatus``).

        Participates in rank-consensus collectives; see the class docstring
        for the symmetry requirement.
        """
        raise NotImplementedError

    @abstractmethod
    def check_gen_transfer_complete(self) -> bool:
        """Return True when no receive-side transfer remains in flight."""
        raise NotImplementedError

    def has_pending_gen_receives(self) -> bool:
        """Check for local generation work without running a collective."""
        return not self.check_gen_transfer_complete()

    @abstractmethod
    def cancel_request(self, req: LlmRequest) -> bool:
        """Best-effort cancellation of ``req``'s in-flight transfers.

        The Python runtime and legacy C++ mode return True only after safe
        cancellation. With C++ in-flight cancellation enabled, True accepts
        the cancellation request; later status polling determines the final
        outcome and safe resource release. False requires a later retry.
        """
        raise NotImplementedError

    def cancel_gen_logically(
            self,
            req: LlmRequest,
            ready: Optional["torch.cuda.Event"] = None,
            *,
            prior_failure: bool = False) -> ReceiveCancellation:
        """Close GEN publication and return its logical cancellation disposition.

        Args:
            req: Model-idle generation request to cancel.
            ready: Unpublished destination's outstanding admission fence, if any.
            prior_failure: An executor failure that preceded cancellation.

        Returns:
            NOT_HANDLED leaves ready with the caller. PENDING, CANCELLED and
            FAILED retain it under the runtime's physical-retirement policy.
            Repeated calls preserve a committed result, including prior failure.
            The caller must use cancel_request separately for release permission.
            The receive owner alone writes py_kv_receive_cancel_outcome, once
            after successful owner closure, as a duplicate-call tombstone. That
            field is not independent access-end evidence. Only the executor
            applies this disposition to LlmRequest.state.
        """
        return ReceiveCancellation.NOT_HANDLED

    def supports_group_receive_cancellation(self) -> bool:
        """Whether this runtime binds owned access, immutable IDs and shared progress.

        This rank-uniform capability permits cancellation agreement in the
        existing receive-progress collective. It does not qualify a new profile.
        """
        return False

    def supports_no_context_gen_cancellation(self, req: LlmRequest) -> bool:
        """Whether this GEN request can cancel without a receive-progress poll."""
        return False

    def take_receive_cancellation_intents(self) -> dict[int, bool]:
        """Take peer intent observed by the existing receive-progress exchange.

        Returns:
            Immutable transfer IDs mapped to prior failure, not release evidence.
            The coordinator must close local publication and supply a real local
            cancellation vote, including any unpublished readiness fence it owns.
        """
        return {}

    def wake_gen_cancellation_poll(self) -> None:
        """Resume receive-status polling on every rank after a shared cancellation vote."""

    def has_pending_gen_cancellation_vote(self) -> bool:
        """Whether this rank must enter the shared receive poll, even without a client abort."""
        return False

    def closed_gen_admission_ids(self) -> frozenset[int]:
        """Wire IDs whose cancellation the GEN ranks saw in their latest progress vote."""
        return frozenset()

    def supports_inflight_request_cancellation(self) -> bool:
        """Return True when in-flight transfers can be cancelled safely."""
        return False

    def context_transfer_is_waiting_for_peer(self, req: LlmRequest) -> bool:
        """Whether a context send is still waiting for its peer to ask for the data.

        ``respond_and_send_async`` only posts the send; nothing is written until
        the generation peer requests it, which can be long after the context
        finished when the peer's request queues behind a full generation batch.
        Runtimes that can observe that boundary report it here so the transfer
        timeout measures the transfer rather than the peer's queueing delay.
        The default keeps the timeout unchanged for runtimes that cannot.
        """
        return False

    def context_transfer_peer_ready_time(self,
                                         req: LlmRequest) -> Optional[float]:
        """``time.monotonic()`` at which every peer rank had asked for this send.

        The transfer timeout is measured from this moment when it is later than
        the send itself. None when unknown, which keeps the timeout unchanged.
        """
        return None

    def supports_idle_request_cancellation(self,
                                           req: Optional[LlmRequest] = None
                                           ) -> bool:
        """Whether cancellation may progress before a model batch.

        Args:
            req: An executor-selected model-idle request, or None to query
                support for removing queued, not-yet-activated requests.

        Returns:
            Eligibility only, not retirement proof. For activated requests,
            cancel_request must still confirm that resources can be released.
        """
        return False

    def has_poisoned_transfer_buffer(self) -> bool:
        """Return True when a cancelled transfer may have corrupted a shared buffer."""
        return False

    def set_queued_request_lookup(self, is_queued: Callable[[int],
                                                            bool]) -> None:
        """Keep publications for requests awaiting executor admission."""

    def forget_context_prefill(self, req: LlmRequest) -> None:
        """Drop prefill bookkeeping when a context request terminates."""

    @abstractmethod
    def prepare_context_requests(self, requests: List[LlmRequest]) -> None:
        """
        Prepare the context request for the cache transceiver in generation-first mode.
        This method should set the context request state to DISAGG_CONTEXT_WAIT_SCHEDULER
        so that it won't be scheduled if the responding generation kvcache request is not
        yet received otherwise set it to CONTEXT_INIT.
        """
        ...

    @abstractmethod
    def get_disaggregated_params(self) -> Dict[str, Any]:
        """
        Return a dictionary form of DisaggregatedParams to be set in the generation request.
        The generation server will use it to get kvcache in generation-first mode.
        """
        ...

    def commit_blocks_for_reuse(self, req: LlmRequest) -> None:
        """Commit received KV blocks to the radix tree for prefix reuse. No-op by default."""

    def set_gen_deferred_receives(self, count: int) -> None:
        """Report how many admitted receives the caller has not started yet. No-op by default."""

    def get_data_transceiver_state(self) -> bytes:
        """Get the serialized DataTransceiverState (CacheState + CommState)."""
        return b""

    def get_status_dump(self) -> str:
        """Return a human-readable dump of transceiver state for debugging hangs."""
        return ""

    def prepare_shutdown(self) -> None:
        """Stop transfers before cache release; keep registrations when supported.

        Backends without separate drain and deregistration phases shut down
        completely here. Raise if transfers may still access the cache; the caller
        retains the cache and may retry.
        """
        self.shutdown()

    def set_execution_stream(self, stream: Any) -> bool:
        """Register the stream the model forwards run on (after warmup).

        Implementations that copy received KV on the GPU order those copies
        on this stream, so a copy never runs concurrently with a forward.
        Returns whether the stream is in use; no-op (False) by default.
        """
        return False

    @kv_hooks.shutdown
    def shutdown(self) -> None:
        """Idempotently stop the transceiver and release registered resources.

        May follow prepare_shutdown() after cache release, so completed
        preparation must prevent further cache-memory access during shutdown.
        """


class BindKvCacheTransceiver(KvCacheTransceiver):

    @property
    def receive_completion_uses_request_state(self) -> bool:
        return True

    def __init__(
        self,
        mapping: Mapping,
        dist: Distributed,
        kv_cache_manager: KVCacheManager,
        attention_type: AttentionTypeCpp,
        cache_transceiver_config: CacheTransceiverConfig,
        mamba_cache_manager: Optional[MambaCacheManager
                                      | CppMambaHybridCacheManager] = None):
        logger.warning_once(
            "The C++ cache transceiver "
            "(cache_transceiver_config.transceiver_runtime='CPP' or None) is "
            "deprecated as of TensorRT-LLM 1.4 (2026-11) and will be removed "
            "after the 3-month migration period; it keeps working until then. "
            "Use the Python transceiver (transceiver_runtime='PYTHON', the "
            "default) with backend='NIXL' and KV cache manager V2. "
            "Experimental in-flight cancellation "
            "(TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL=1) still requires a "
            "supported C++ configuration until Python support is available. See "
            "https://github.com/NVIDIA/TensorRT-LLM#deprecation-policy",
            key="deprecated_cpp_cache_transceiver")
        _validate_disagg_inflight_cancel_config(cache_transceiver_config)
        validate_transfer_mapping(mapping)
        world_config = mapping_to_world_config(mapping)
        # Filter out mamba/recurrent state layers (kv_heads == 0) so that
        # CacheState::ModelConfig::mNbKvHeadsPerLayer only contains attention
        # layers — matching the factory path (modelConfig.getNumKvHeadsPerLayer()).
        # This is critical: splitKVCacheDispatch uses mNbKvHeadsPerLayer.size()
        # as the layer count for the CUDA kernel grid dimension.
        total_num_kv_heads_per_layer = [
            h for h in kv_cache_manager.total_num_kv_heads_per_layer if h > 0
        ]
        head_dim = kv_cache_manager.head_dim
        tokens_per_block = kv_cache_manager.tokens_per_block
        dtype = kv_cache_manager.dtype
        # Get the *attention* layer count per PP rank (C++ uses this as
        # mAttentionLayerNumPerPP).  For CppMambaHybridCacheManager the local
        # pp_layers list includes mamba layers (kv_heads == 0); those must be
        # excluded so the C++ buffer-size calculations stay correct.
        pp_layer_num = sum(1 for h in kv_cache_manager.num_kv_heads_per_layer
                           if h > 0)
        pp_layer_num_per_pp_rank = dist.pp_allgather(pp_layer_num)

        self.kv_transfer_timeout_ms = cache_transceiver_config.kv_transfer_timeout_ms
        self.kv_transfer_sender_future_timeout_ms = cache_transceiver_config.kv_transfer_sender_future_timeout_ms
        self.kv_transfer_poll_interval_ms = cache_transceiver_config.kv_transfer_poll_interval_ms
        self._supports_inflight_request_cancellation = (
            _is_disagg_inflight_cancel_config_supported(
                cache_transceiver_config))

        # Per-PP indexer k-cache layer counts. With a masked indexer pool
        # (per-layer indexer mask, e.g. GLM 5.2 cross-layer indexer sharing)
        # only full-indexer layers own a pool row, so the counts can be
        # smaller than the attention layer counts.
        indexer_layer_num_per_pp_rank = []
        if getattr(kv_cache_manager, "enable_indexer_k_cache", False):
            local_indexer_mask = getattr(kv_cache_manager,
                                         "indexer_k_cache_local_layer_mask",
                                         None)
            local_indexer_layer_num = (sum(local_indexer_mask)
                                       if local_indexer_mask is not None else
                                       pp_layer_num)
            indexer_layer_num_per_pp_rank = dist.pp_allgather(
                local_indexer_layer_num)

        # Get RNN layer distribution if mamba_cache_manager is provided.
        rnn_layer_num_per_pp_rank = []
        if mamba_cache_manager is not None:
            if isinstance(mamba_cache_manager, CppMambaHybridCacheManager):
                # Unified pool path: RNN model config is in LinearAttentionMetadata,
                # C++ reads it from BlockManager during CacheTransceiver construction.
                rnn_layer_num_per_pp_rank = dist.pp_allgather(
                    mamba_cache_manager.local_num_mamba_layers)
            else:
                # The standalone manager holds its layer offsets in the Python implementation.
                rnn_layer_num_per_pp_rank = dist.pp_allgather(
                    len(mamba_cache_manager._impl.mamba_layer_offsets))
                logger.info(
                    f"RNN state transfer enabled: rnn_layer_num_per_pp={rnn_layer_num_per_pp_rank}"
                )

        if cache_transceiver_config.kv_cache_bounce_size_mb > 0:
            logger.warning(
                "kv_cache_bounce_size_mb (the transfer-agent bounce buffer) is only supported by "
                "the Python (v2) transceiver; ignored on the C++ transceiver path"
            )
        explicit_fields = getattr(cache_transceiver_config, "model_fields_set",
                                  ())
        ignored_nixl_fields = sorted(field for field in (
            "nixl_progress_thread_delay_us",
            "nixl_num_workers",
            "enable_nixl_numa_affinity",
        ) if field in explicit_fields or (
            field == "nixl_num_workers"
            and cache_transceiver_config.nixl_num_workers is not None
        ) or (
            field == "nixl_progress_thread_delay_us" and
            cache_transceiver_config.nixl_progress_thread_delay_us is not None))
        if ignored_nixl_fields:
            logger.warning(
                f"{', '.join(ignored_nixl_fields)} "
                f"{'is' if len(ignored_nixl_fields) == 1 else 'are'} only supported by "
                "the Python (v2) transceiver; ignored on the C++ transceiver path"
            )

        # AgentConnectionManager registers the staging buffers until teardown.
        # Remapping executor_extra would leave connected peers with stale keys.
        from .. import virtual_memory
        resident = (cache_transceiver_config.backend in ("NIXL", "MOONCAKE")
                    and virtual_memory.current_tag() is not None)
        with virtual_memory.maybe_scope(resident,
                                        "_resident_transfer_buffers") as pool:
            self._transfer_buffer_pool = pool
            self.impl = CacheTransceiverCpp(
                kv_cache_manager.impl, total_num_kv_heads_per_layer, head_dim,
                tokens_per_block, world_config, pp_layer_num_per_pp_rank, dtype,
                attention_type, cache_transceiver_config._to_pybind(),
                rnn_layer_num_per_pp_rank, indexer_layer_num_per_pp_rank)

    @kv_hooks.submit("send")
    def respond_and_send_async(self, req: LlmRequest) -> None:
        return self.impl.respond_and_send_async(req)

    @kv_hooks.submit("recv", synchronous=True)
    def request_and_receive_sync(self, req: LlmRequest) -> None:
        return self.impl.request_and_receive_sync(req)

    @kv_hooks.submit("recv")
    def request_and_receive_async(self, req: LlmRequest) -> None:
        return self.impl.request_and_receive_async(req)

    @kv_hooks.context_poll
    def check_context_transfer_status(
            self,
            at_least_request_num: Optional[int],
            mark_complete: bool = False) -> CtxTransferStatus:
        completed_ids, error_ids = self.impl.check_context_transfer_status(
            at_least_request_num, mark_complete)
        return CtxTransferStatus(completed_ids, error_ids)

    @kv_hooks.generation_poll
    def check_gen_transfer_status(
            self, at_least_request_num: Optional[int]) -> GenTransferStatus:
        # The C++ runtime reports outcomes via request-state mutation only,
        # so the returned lists are empty by design.
        self.impl.check_gen_transfer_status(at_least_request_num)
        return GenTransferStatus([], [], [])

    def check_gen_transfer_complete(self) -> bool:
        return self.impl.check_gen_transfer_complete()

    @kv_hooks.cancel
    def cancel_request(self, req: LlmRequest) -> bool:
        return self.impl.cancel_request(req)

    def prepare_shutdown(self) -> None:
        """Native preparation is a no-op. Only final shutdown ends observation."""

    def __enter__(self) -> "BindKvCacheTransceiver":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()

    def supports_inflight_request_cancellation(self) -> bool:
        return self._supports_inflight_request_cancellation

    def has_poisoned_transfer_buffer(self) -> bool:
        if not is_disagg_inflight_cancel_enabled():
            return False
        return self.impl.has_poisoned_transfer_buffer()

    def get_status_dump(self) -> str:
        return self.impl.get_status_dump()

    def prepare_context_requests(self, requests: List[LlmRequest]) -> None:
        # not implemented, an empty placeholder to allow being invoked unconditionally
        ...

    def get_data_transceiver_state(self) -> bytes:
        return self.impl.get_serialized_data_transceiver_state()

    def get_disaggregated_params(self):
        # Cpp kv cache transceiver will set the disaggregated params to context response
        # Only new py cache transceiver will support gen-first disagg
        return {}


class CacheTransBufferManager:

    def __init__(self, kv_cache_manager: KVCacheManager, max_num_tokens: int):
        self.impl = CacheTransBufferManagerCpp(kv_cache_manager.impl,
                                               max_num_tokens)

    @staticmethod
    def pre_alloc_buffer_size(
            kv_cache_size_bytes_per_token_per_window: dict[int, int],
            tokens_per_block: int,
            cache_transceiver_config: CacheTransceiverConfig):
        return CacheTransBufferManagerCpp.pre_alloc_buffer_size(
            kv_cache_size_bytes_per_token_per_window, tokens_per_block,
            cache_transceiver_config)
