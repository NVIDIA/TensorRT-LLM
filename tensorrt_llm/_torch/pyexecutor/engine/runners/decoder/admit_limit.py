# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV cache admit-limit pruning for decode CUDA graph capture.

When any of ``expected_isl``, ``expected_osl``, or ``expected_shared_prefix_tokens > 0``
is set on ``DecodeCudaGraphConfig`` (without an explicit ``batch_sizes`` list),
this module bounds the captured decode CUDA graph batch sizes to the largest
batch size the KV cache can admit at the declared lengths:

- During KV-cache estimation (``is_estimating_kv_cache=True``), it projects an
  upper bound on the final KV cache from free GPU memory plus temporary KV
  bytes, and drops graph sizes above that bound *before* estimation capture so
  their graph pools never inflate peak profiling memory.
- During final warmup (``is_estimating_kv_cache=False``), it measures the exact
  admissible request count via ``add_dummy_requests`` (immediately releasing
  every trial request) and trims any remaining sizes above that limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative import get_draft_kv_cache_manager
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, DecodingBaseConfig
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.config import DecoderRunnerConfig
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
    from tensorrt_llm.mapping import Mapping


@dataclass(frozen=True)
class _DraftShape:
    """Linear speculative-decoding draft token counts for KV allocation."""

    tokens: int = 0
    kv_reserve: int = 0


def _skip_collectives(dist: Distributed | None, mapping: Mapping) -> bool:
    return dist is None or dist.world_size <= 1 or mapping.dwdp_enabled


def _allreduce_min(dist: Distributed | None, mapping: Mapping, value: int) -> int:
    if _skip_collectives(dist, mapping):
        return value
    return int(dist.allreduce(float(value), op=ReduceOp.MIN))


def _all_ranks_ok(dist: Distributed | None, mapping: Mapping, ok: bool) -> bool:
    return _allreduce_min(dist, mapping, 1 if ok else 0) == 1


def _batch_sizes_set_by_user(cuda_graph_config: Any) -> bool:
    if not getattr(cuda_graph_config, "batch_sizes", None):
        return False
    if hasattr(cuda_graph_config, "_user_set_batch_sizes"):
        return bool(cuda_graph_config._user_set_batch_sizes)
    return "batch_sizes" in getattr(cuda_graph_config, "model_fields_set", ())


def _has_sliding_window(managers: list[Any], request_tokens: int) -> bool:
    for manager in managers:
        windows = getattr(manager, "max_attention_window_vec", None)
        if not windows:
            continue
        if any(
            isinstance(w, int) and not isinstance(w, bool) and 0 < w < request_tokens
            for w in windows
        ):
            return True
    return False


def _cutoff_for_admissible(sizes: list[int], admissible: int, *, enable_padding: bool) -> int:
    if enable_padding:
        return min((size for size in sizes if size >= admissible), default=sizes[-1])
    return admissible


def _draft_shape(config: DecoderRunnerConfig) -> _DraftShape | None:
    spec: DecodingBaseConfig | None = config.spec_config
    if spec is None:
        return _DraftShape()
    if getattr(spec, "spec_dec_mode", None) is not None and not spec.spec_dec_mode.use_one_engine():
        return None
    if getattr(spec, "use_dynamic_tree", False) or getattr(spec, "eagle_choices", None) is not None:
        return None
    tokens = int(config.max_draft_len)
    if tokens <= 0:
        return _DraftShape()
    return _DraftShape(tokens=tokens, kv_reserve=int(config.max_total_draft_tokens))


def _scheduler_counts_osl(
    config: DecoderRunnerConfig,
    kv_cache_manager: Any,
) -> bool | None:
    """Return whether KVCacheV2Scheduler reserves expected_osl on admission, or None."""
    policy = config.capacity_scheduler_policy
    if policy == CapacitySchedulerPolicy.GUARANTEED_NO_EVICT:
        # KVCacheV2Scheduler keeps GUARANTEED_NO_EVICT only when the manager reserves
        # completion; otherwise it falls back to MAX_UTILIZATION. An estimation build
        # never reserves, so it reports whether the serving build will.
        if getattr(kv_cache_manager, "is_estimating_kv_cache", False):
            return bool(getattr(kv_cache_manager, "expects_completion_reservation", False))
        return bool(getattr(kv_cache_manager, "reserves_completion", False))
    if policy in (
        CapacitySchedulerPolicy.MAX_UTILIZATION,
        CapacitySchedulerPolicy.STATIC_BATCH,
    ):
        # KVCacheV2Scheduler treats STATIC_BATCH as MAX_UTILIZATION
        # (prompt-only reservation on admission).
        return False
    return None


def _request_shape(
    config: DecoderRunnerConfig,
    kv_cache_manager: Any,
    *,
    expected_isl: int,
    expected_osl: int,
    expected_shared_prefix_tokens: int,
    counts_osl: bool,
) -> tuple[int, int]:
    """Return (KV tokens per request, shared prefix tokens stored once under block reuse)."""
    limit = int(config.max_seq_len)
    isl = min(int(expected_isl), limit)
    tokens = min(isl + (int(expected_osl) if counts_osl else 0), limit)
    shared = 0
    tokens_per_block = int(getattr(kv_cache_manager, "tokens_per_block", 0) or 0)
    if getattr(kv_cache_manager, "enable_block_reuse", False) and tokens_per_block > 0:
        reusable = max(0, min(int(expected_shared_prefix_tokens), isl - 1))
        shared = reusable // tokens_per_block * tokens_per_block
    return tokens, shared


def _apply_decode_top(
    config: DecoderRunnerConfig,
    cuda_graph_runner: CUDAGraphRunner,
    decode_top: int,
    *,
    decode_limit: int,
) -> list[int]:
    """Trim capture to ``decode_top`` and record ``decode_limit``, the concurrency it serves."""
    kept = sorted(size for size in config.cuda_graph_batch_sizes if size <= decode_top)
    if not kept:
        return sorted(config.cuda_graph_batch_sizes)
    config.cuda_graph_batch_sizes[:] = kept
    cuda_graph_runner.supported_batch_sizes = config.cuda_graph_batch_sizes
    cuda_graph_runner.max_supported_batch_size = kept[-1]
    previous = getattr(cuda_graph_runner, "reactgraph_decode_limit", None)
    cuda_graph_runner.reactgraph_decode_limit = (
        decode_limit if previous is None else min(previous, decode_limit)
    )
    return kept


def _log_estimation_skip(mapping: Mapping, reason: str) -> None:
    if mapping.rank == 0:
        logger.info(
            f"ReactGraph estimation admit bound skipped: {reason}; "
            "final warmup measures the admit limit"
        )


def _cut_estimation_admit_bound(
    config: DecoderRunnerConfig,
    cuda_graph_runner: CUDAGraphRunner,
    resource_manager: ResourceManager,
    kv_cache_manager: Any,
    dist: Distributed | None,
    mapping: Mapping,
    *,
    expected_isl: int,
    expected_osl: int,
    expected_shared_prefix_tokens: int,
    counts_osl: bool,
) -> list[int] | None:
    """Trim estimation capture to the projected upper bound on final KV capacity."""
    fraction = config.free_gpu_memory_fraction
    draft_kv = (
        None
        if config.spec_config is None
        else resource_manager.get_resource_manager(ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
    )
    managers = [kv_cache_manager] if draft_kv is None else [kv_cache_manager, draft_kv]
    request_tokens, shared = _request_shape(
        config,
        kv_cache_manager,
        expected_isl=expected_isl,
        expected_osl=expected_osl,
        expected_shared_prefix_tokens=expected_shared_prefix_tokens,
        counts_osl=counts_osl,
    )
    can_project = (
        fraction is not None
        and all(
            hasattr(m, "get_kv_cache_stats") and hasattr(m, "get_cache_bytes_per_token")
            for m in managers
        )
        and not _has_sliding_window(managers, request_tokens)
        and not any(getattr(m, "final_derives_attention_windows", False) for m in managers)
        and not any(getattr(m, "keeps_recurrent_state", False) for m in managers)
    )
    if not _all_ranks_ok(dist, mapping, can_project):
        _log_estimation_skip(mapping, "the KV cache layout cannot project final capacity")
        return None

    free_bytes = 0
    temporary_bytes = 0
    bytes_per_token = 0
    query_ok = True
    try:
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
        temporary_bytes = sum(int(m.get_kv_cache_stats().allocated_bytes) for m in managers)
        bytes_per_token = sum(int(m.get_cache_bytes_per_token()) for m in managers)
    except Exception as exc:  # noqa: BLE001
        query_ok = False
        logger.warning(
            f"ReactGraph estimation admit bound: KV capacity query failed on rank {mapping.rank}: "
            f"{exc}"
        )
    if not _all_ranks_ok(dist, mapping, query_ok):
        _log_estimation_skip(mapping, "a KV capacity query failed")
        return None

    kv_bytes = int((free_bytes + temporary_bytes) * float(fraction))
    if not _all_ranks_ok(dist, mapping, bytes_per_token > 0):
        _log_estimation_skip(mapping, "a KV cache reports no KV bytes per token")
        return None

    tokens = kv_bytes // bytes_per_token
    local_bound = (
        0
        if tokens < request_tokens
        else 1 + (tokens - request_tokens) // max(1, request_tokens - shared)
    )
    bound = _allreduce_min(dist, mapping, local_bound)
    if bound <= 0:
        _log_estimation_skip(
            mapping, f"one request ({request_tokens} tokens) does not fit in the projected KV cache"
        )
        return None

    sizes = sorted(config.cuda_graph_batch_sizes)
    enable_padding = bool(getattr(config.cuda_graph_config, "enable_padding", False))
    admissible_top = _cutoff_for_admissible(sizes, bound, enable_padding=enable_padding)
    kept = _apply_decode_top(config, cuda_graph_runner, admissible_top, decode_limit=bound)
    if mapping.rank == 0:
        lengths = "expected_isl + expected_osl" if counts_osl else "expected_isl"
        logger.info(
            f"ReactGraph estimation admit bound: final KV cache (at most {kv_bytes / 2**30:.2f} GiB "
            f"on rank 0) holds at most {bound} requests at {lengths} ({request_tokens} tokens); "
            f"estimation capture keeps {kept}"
        )
    return kept


def _measure_final_admit_limit(
    config: DecoderRunnerConfig,
    resource_manager: ResourceManager,
    kv_cache_manager: KVCacheManagerV2,
    draft: _DraftShape,
    *,
    expected_isl: int,
    expected_osl: int,
    expected_shared_prefix_tokens: int,
    counts_osl: bool,
    max_size: int,
) -> int:
    draft_kv = (
        None
        if config.spec_config is None
        else get_draft_kv_cache_manager(config.spec_config, resource_manager)
    )
    tokens, shared = _request_shape(
        config,
        kv_cache_manager,
        expected_isl=expected_isl,
        expected_osl=expected_osl,
        expected_shared_prefix_tokens=expected_shared_prefix_tokens,
        counts_osl=counts_osl,
    )
    num_locality_domains = int(getattr(kv_cache_manager, "num_locality_domains", 1) or 1)
    allocated: list[Any] = []
    unexpected_exc: Exception | None = None
    try:
        while len(allocated) < max_size:
            count = len(allocated)
            trial_tokens = max(1, tokens - shared) if count else tokens
            locality_kwargs: dict[str, Any] = (
                {"locality_domain_ids": [count % num_locality_domains]}
                if num_locality_domains > 1
                else {}
            )
            requests = kv_cache_manager.add_dummy_requests(
                request_ids=[count],
                token_nums=[trial_tokens],
                is_gen=True,
                max_num_draft_tokens=draft.tokens,
                kv_reserve_draft_tokens=draft.kv_reserve,
                use_mrope=config.use_mrope,
                max_beam_width=config.max_beam_width,
                draft_kv_cache_manager=draft_kv,
                **locality_kwargs,
            )
            if not requests:
                break
            allocated.extend(requests)
        return len(allocated)
    except Exception as exc:  # noqa: BLE001
        unexpected_exc = exc
        raise
    finally:
        cleanup_exc: Exception | None = None
        for req in allocated:
            try:
                kv_cache_manager.free_resources(req)
            except Exception as exc:  # noqa: BLE001
                if cleanup_exc is None:
                    cleanup_exc = exc
            if draft_kv is not None:
                try:
                    draft_kv.free_resources(req)
                except Exception as exc:  # noqa: BLE001
                    if cleanup_exc is None:
                        cleanup_exc = exc
        if cleanup_exc is not None and unexpected_exc is None:
            raise cleanup_exc


def apply_admit_limit(
    config: DecoderRunnerConfig,
    cuda_graph_runner: CUDAGraphRunner,
    resource_manager: ResourceManager,
    dist: Distributed | None,
    mapping: Mapping,
) -> list[int] | None:
    """Trim decode CUDA graph batch sizes to the KV cache admit limit.

    Runs both during KV-cache estimation (projected upper bound before
    estimation capture) and during final warmup (exact measured admit limit).
    Returns the kept batch sizes when trimming is evaluated, or ``None`` when
    disabled or not applicable.
    """
    cuda_graph_config = config.cuda_graph_config
    if cuda_graph_config is None:
        return None
    expected_isl = getattr(cuda_graph_config, "expected_isl", None)
    expected_osl = getattr(cuda_graph_config, "expected_osl", None)
    expected_shared_prefix_tokens = getattr(cuda_graph_config, "expected_shared_prefix_tokens", 0)
    if expected_isl is None and expected_osl is None and not expected_shared_prefix_tokens:
        return None
    if _batch_sizes_set_by_user(cuda_graph_config):
        if mapping.rank == 0:
            logger.warning(
                "ReactGraph admit-limit pruning skipped: cuda_graph_config.batch_sizes is set "
                "explicitly"
            )
        return None
    kv_cache_manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    sizes = sorted(config.cuda_graph_batch_sizes)
    draft = _draft_shape(config)
    counts_osl = (
        _scheduler_counts_osl(config, kv_cache_manager) if kv_cache_manager is not None else None
    )
    ineligible = [
        reason
        for ok, reason in (
            (
                expected_isl is not None and expected_osl is not None,
                "expected_isl and expected_osl are not both set",
            ),
            (bool(sizes), "no decode CUDA graph batch sizes"),
            (kv_cache_manager is not None, "no KV cache manager"),
            (
                kv_cache_manager is None or isinstance(kv_cache_manager, KVCacheManagerV2),
                "KV cache manager is not KVCacheManagerV2",
            ),
            (
                getattr(kv_cache_manager, "context_swa_layer_limit", None) is None,
                "the KV cache limits context sliding-window layers",
            ),
            (
                getattr(kv_cache_manager, "is_context_only_cache", False) is not True,
                "the KV cache is context-only",
            ),
            (
                not getattr(kv_cache_manager, "keeps_recurrent_state", False),
                "the KV cache keeps recurrent state",
            ),
            (
                getattr(kv_cache_manager, "prompt_budget", None) is None,
                "the KV cache keeps a prompt budget",
            ),
            (
                resource_manager.get_resource_manager(ResourceManagerType.CROSS_KV_CACHE_MANAGER)
                is None,
                "cross-attention KV cache",
            ),
            (config.max_beam_width == 1, "max_beam_width is above 1"),
            (draft is not None, "unsupported speculative decoding mode"),
            (counts_osl is not None, "unsupported capacity scheduler policy"),
            (not mapping.dwdp_enabled, "DWDP is enabled"),
            (not mapping.has_cp_helix(), "Helix context parallelism"),
        )
        if not ok
    ]
    if not _all_ranks_ok(dist, mapping, not ineligible):
        if mapping.rank == 0:
            logger.info(
                "ReactGraph admit-limit pruning skipped: "
                f"{'; '.join(ineligible) or 'another rank is ineligible'}"
            )
        return None

    assert expected_isl is not None and expected_osl is not None
    assert draft is not None and counts_osl is not None

    if getattr(kv_cache_manager, "is_estimating_kv_cache", False):
        return _cut_estimation_admit_bound(
            config,
            cuda_graph_runner,
            resource_manager,
            kv_cache_manager,
            dist,
            mapping,
            expected_isl=expected_isl,
            expected_osl=expected_osl,
            expected_shared_prefix_tokens=expected_shared_prefix_tokens,
            counts_osl=counts_osl,
        )

    draft_len_mapping = getattr(cuda_graph_runner, "dynamic_draft_len_mapping", None)
    if draft_len_mapping:
        min_draft_len = min(draft_len_mapping.get(size, draft.tokens) for size in sizes)
        draft = _DraftShape(
            tokens=min(draft.tokens, min_draft_len),
            kv_reserve=min(draft.kv_reserve, min_draft_len),
        )
    probe_exc: Exception | None = None
    try:
        local_admissible = _measure_final_admit_limit(
            config,
            resource_manager,
            kv_cache_manager,
            draft,
            expected_isl=expected_isl,
            expected_osl=expected_osl,
            expected_shared_prefix_tokens=expected_shared_prefix_tokens,
            counts_osl=counts_osl,
            max_size=sizes[-1],
        )
    except Exception as exc:  # noqa: BLE001
        probe_exc = exc
        local_admissible = -1
    if not _all_ranks_ok(dist, mapping, probe_exc is None):
        if probe_exc is not None:
            raise probe_exc
        raise RuntimeError("ReactGraph final admit-limit probe failed on another rank.")
    admissible = _allreduce_min(dist, mapping, local_admissible)
    lengths = "expected_isl + expected_osl" if counts_osl else "expected_isl"
    request_tokens, _ = _request_shape(
        config,
        kv_cache_manager,
        expected_isl=expected_isl,
        expected_osl=expected_osl,
        expected_shared_prefix_tokens=expected_shared_prefix_tokens,
        counts_osl=counts_osl,
    )
    if admissible <= 0:
        if mapping.rank == 0:
            logger.warning(
                f"ReactGraph admit-limit pruning skipped: one request at {lengths} "
                f"({request_tokens} tokens) does not fit in the KV cache on every rank; "
                "keeping all decode CUDA graphs"
            )
        return None
    enable_padding = bool(getattr(cuda_graph_config, "enable_padding", False))
    admissible_top = _cutoff_for_admissible(sizes, admissible, enable_padding=enable_padding)
    kept = (
        _apply_decode_top(config, cuda_graph_runner, admissible_top, decode_limit=admissible)
        if admissible_top < sizes[-1]
        else sizes
    )
    if mapping.rank == 0:
        logger.info(
            f"ReactGraph admit limit: KV cache holds "
            f"{'at least ' if admissible >= sizes[-1] else ''}{admissible} requests at {lengths} "
            f"({request_tokens} tokens, expected_shared_prefix_tokens={expected_shared_prefix_tokens}); "
            f"keeping {len(kept)} of {len(sizes)} decode CUDA graphs (up to batch {kept[-1]})"
        )
    return kept
