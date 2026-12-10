# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder warmup."""

from __future__ import annotations

import contextlib
import gc
import os
import time
from collections.abc import Callable
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.attention.backends.fmha.prims_ts_mla_warmup import PrimsTSDenseMlaWarmup
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner, autotune, build_kernels
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.distributed.ops import warmup_named_allreduce_topologies
from tensorrt_llm._torch.kernel_builder import KernelBuilder
from tensorrt_llm._torch.memory_buffer_utils import clear_memory_buffers
from tensorrt_llm._torch.models.modeling_utils import timing_metric
from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.nccl_window_graph import nccl_window_allocation_suppressed
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.context import enable_parent_moe_graph
from tensorrt_llm._torch.pyexecutor.config_utils import is_decode_only
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    ResourceManager,
    ResourceManagerType,
    is_context_only_kv_cache,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of
from tensorrt_llm._torch.pyexecutor.sampler.ops.flashinfer import (
    queue_sampling_module_build,
    warmup_sampling_module,
    warmup_topk_module,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.trace_log_utils import log_mem_snapshot
from tensorrt_llm._torch.pyexecutor.workspace import EagerWorkspaceReclaimer
from tensorrt_llm._torch.speculative import get_draft_kv_cache_manager
from tensorrt_llm._torch.speculative.utils import get_static_draft_len
from tensorrt_llm._utils import global_mpi_rank
from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType, Mapping

from .metadata import resolve_mamba_metadata_cls

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm._torch.pyexecutor.warmup_timer import _WarmupTimer
    from tensorrt_llm.llmapi.llm_args import BaseSparseAttentionConfig

    from .config import DecoderRunnerConfig
    from .dummy_requests import DummyRequestFactory
    from .graphs import DecoderCudaGraphs, ForwardWarmup
    from .inputs import DecoderInputPreparer
    from .metadata import DecoderMetadata


class AutotunerWarmupMode(Enum):
    """Batches the autotuner warmup tunes on."""

    # A context batch, then a single generation request.
    CONTEXT_AND_SINGLE_GENERATION = auto()
    # A context batch, then a max_batch_size generation batch: aggregated
    # helix ranks both prefill and decode full batches.
    CONTEXT_AND_FULL_GENERATION = auto()
    # Only a max_batch_size generation batch: helix ranks on a disaggregated
    # generation server never prefill.
    GENERATION_ONLY = auto()


def _gather_prewarm_errors(
    dist: Distributed | None, mapping: Mapping, error: str | None = None
) -> list[str | None]:
    """Align the tensor and context parallel peers after local kernel preparation."""
    if dist is not None:
        if mapping.cp_size > 1:
            return dist.tp_cp_allgather(error)
        if mapping.tp_size > 1:
            return dist.tp_allgather(error)
    return [error]


class WarmupAgreement:
    """Keeps every rank of a warmup forward on the same shapes and phases."""

    def __init__(self, dist: Distributed | None, mapping: Mapping) -> None:
        self.dist = dist
        self.mapping = mapping

    def is_distributed_forward(self) -> bool:
        """Return whether model forward can communicate with peer workers.

        ``dist`` is optional. An engine built without a communicator cannot
        enter a collective at all, so it has no peers to strand and every
        warmup failure stays rank-local.
        """
        if self.dist is None:
            return False
        return self.dist.world_size > 1 or self.mapping.dwdp_enabled

    def allgather(self) -> Callable[[int], list[int]] | None:
        """Return an allgather over the ranks this warmup forward synchronizes with.

        ``None`` means agreement cannot be established here, so a missing batch
        stays fatal rather than being skipped unilaterally.

        DWDP is the case that cannot be answered: its peers are reached through
        a ``COMM_WORLD``-derived subgroup built in ``dwdp.py``, not through
        ``self.dist``, so a ``self.dist`` allgather would report a unanimity it
        never observed.
        """
        if self.dist is None or self.mapping.dwdp_enabled:
            return None
        if self.dist.world_size <= 1:
            return None
        return self.dist.allgather

    def agree_flag(self, flag: bool) -> bool:
        """Reduce a phase-entry decision to one the whole forward group shares.

        Several predicates that gate a warmup phase are rank-local. The
        capturable guided decoder is installed only on the last pipeline rank,
        so ``guided_decoder is None`` -- and through it
        ``can_run_general_warmup`` -- differs across pipeline stages. Mamba's
        entry test reads this rank's free KV capacity. Letting one rank enter a
        phase its peers skip strands whoever enters the collective, and it also
        unbalances the per-shape agreement below.

        Any rank opting out takes the whole group out with it.
        """
        allgather = self.allgather()
        if allgather is None:
            return flag
        return all(allgather(int(flag)))

    def agree_shapes(self, configs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Reduce warmup shapes to the ones every rank in the group proposed.

        ``_get_max_shape_warmup_requests`` derives shapes from this rank's free
        KV capacity, so under attention-DP the values -- and, once
        ``dict.fromkeys`` drops a collision, the length -- differ per rank.
        Ranks would then walk different loops and meet in different forwards.

        The intersection keeps rank 0's ordering, which matters because the
        general warmup list is ordered for torch.compile specialization.
        """
        allgather = self.allgather()
        if allgather is None:
            return configs
        per_rank = allgather([list(config) for config in configs])
        shared = set.intersection(
            *({tuple(config) for config in rank_configs} for rank_configs in per_rank)
        )
        agreed = [config for config in configs if config in shared]
        dropped = [config for config in configs if config not in shared]
        if dropped:
            logger.warning(
                f"Dropping warmup shapes {dropped} that not every rank could "
                f"propose; per-rank KV capacity differs. Remaining: {agreed}."
            )
        return agreed

    def should_run_warmup_batch(
        self, batch: ScheduledRequests | None, num_tokens: int, shape: str
    ) -> bool:
        """Decide whether this warmup shape runs, is skipped, or fails the rank.

        A rank that skips a shape its peers run leaves them blocked in that
        forward's collectives for the rest of the job. Skipping is therefore
        safe exactly when every rank in the forward group skips too, and an
        allgather establishes that before any rank enters the forward.

        The plan agreed by ``_agree_warmup_plan`` is what makes that allgather
        safe: every rank walks the same shape list, so this runs the same
        number of times everywhere.
        """
        if not self.is_distributed_forward():
            if batch is not None:
                return True
            # Safe to skip, but never silently: a skip during KV cache
            # estimation makes the profiling peak unrepresentative of
            # this shape.
            logger.warning(f"Skipping warmup shape ({shape}): not enough KV cache space.")
            return False

        allgather = self.allgather()
        if allgather is None:
            # No reachable group to agree with. Keep the TP-only check, which
            # still catches the attention-DP asymmetry it was written for.
            self.assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
            if batch is None:
                raise RuntimeError(
                    f"Warmup batch creation failed for shape ({shape}) on "
                    f"global_rank={global_mpi_rank()}, "
                    f"model_rank={self.dist.rank}, and this topology offers no "
                    f"way to confirm that peers are skipping it too. They may "
                    f"already be inside the matching forward, so this rank "
                    f"cannot skip the shape without stranding them."
                )
            return True

        flags = list(allgather(int(batch is not None)))
        if all(flags):
            return True
        if not any(flags):
            # Every rank in the forward group is skipping, so none of them is
            # left inside a collective. This is the ordinary outcome for a
            # shape that does not fit the configuration at all, such as a
            # mixed context+generation shape under ``max_batch_size=1``.
            logger.info(
                f"Skipping warmup shape ({shape}) on all "
                f"{len(flags)} ranks: not enough KV cache space."
            )
            return False

        all_tokens = list(allgather(num_tokens))
        failed_ranks = [i for i, flag in enumerate(flags) if not flag]
        raise RuntimeError(
            f"Warmup batch creation failed for shape ({shape}) on rank(s) "
            f"{failed_ranks} but succeeded on others, so entering this forward "
            f"would deadlock the ranks that still hold a batch. Per-rank "
            f"curr_max_num_tokens: {all_tokens}. This indicates asymmetric KV "
            f"cache capacity across ranks. Consider increasing "
            f"--kv_cache_free_gpu_mem_fraction."
        )

    def agree_capture_batch(
        self, batch: ScheduledRequests | None, label: str, batch_size: int, draft_len: int
    ) -> bool:
        """Whether every rank of the forward group captures this generation graph: free KV
        differs per rank under attention DP, so a graph any rank cannot fit is skipped on all."""
        allgather = self.allgather()
        flags = [int(batch is not None)]
        if allgather is not None:
            flags = list(allgather(flags[0]))
        if all(flags):
            return True
        # During KV cache estimation a skip makes the profiling peak unrepresentative (the
        # final executor still captures this graph), so it is never silent.
        where = ""
        if len(flags) > 1:
            where = f" on rank(s) {[rank for rank, flag in enumerate(flags) if not flag]}"
        logger.warning(
            f"Skipping CUDA graph warmup ({label}) for batch size={batch_size}, "
            f"draft_len={draft_len}: not enough KV cache space{where}."
        )
        return False

    def assert_all_tp_ranks_have_warmup_batch(self, batch, num_tokens: int) -> None:
        """Assert every TP rank has a valid warmup batch, or raise with diagnostics.

        Under attention-DP, each rank's KV cache available capacity can differ at
        runtime, causing _create_warmup_request to return None on some ranks while
        others proceed into forward() with tp_comm collectives — deadlocking the
        job. This check prevents the deadlock by failing early with diagnostic info.

        ``tp_size`` alone does not establish that peers are reachable: ``dist``
        is optional, and without a communicator there is no tp_comm collective
        to deadlock in.
        """
        if self.mapping.tp_size <= 1 or self.dist is None:
            return
        has_batch = int(batch is not None)
        all_flags = list(self.dist.tp_allgather(has_batch))
        if any(all_flags) and not all(all_flags):
            # Gather token counts for diagnostics
            all_tokens = list(self.dist.tp_allgather(num_tokens))
            failed_ranks = [i for i, f in enumerate(all_flags) if not f]
            raise RuntimeError(
                f"Warmup batch creation failed on TP rank(s) {failed_ranks} "
                f"but succeeded on others. This would cause a collective "
                f"deadlock. Per-rank curr_max_num_tokens: {all_tokens}. "
                f"This indicates asymmetric KV cache capacity across TP ranks. "
                f"Consider increasing --kv_cache_free_gpu_mem_fraction."
            )


def _eager_gemm_max_rows(config: DecoderRunnerConfig, mapping: Mapping) -> int | None:
    """Most rows an eager GEMM runs, or None where a drafter may run any number.

    Without a drafter that computes, no GEMM has more rows than a step's tokens, which attention
    DP gathers over the TP group; NGram drafts are prefix lookups. Any other drafter, a
    user-provided one included, can run more rows than its target verifies.
    """
    spec_config = config.spec_config
    if spec_config is not None and not spec_config.spec_dec_mode.is_ngram():
        return None
    max_rows = config.max_num_tokens
    if mapping.enable_attention_dp:
        max_rows *= mapping.tp_size
    return max_rows


class DecoderWarmup:
    """Warms up decoder execution before serving.

    Runs the kernel JIT and autotuning passes, specializes torch.compile
    shapes, pre-populates the memory pool and captures the CUDA graphs.
    """

    def __init__(
        self,
        *,
        config: DecoderRunnerConfig,
        mapping: Mapping,
        dist: Distributed | None,
        model: torch.nn.Module,
        sparse_attention_config: BaseSparseAttentionConfig | None,
        warmup_timer: _WarmupTimer,
        metrics: dict[str, float],
        agreement: WarmupAgreement,
        metadata: DecoderMetadata,
        dummy_requests: DummyRequestFactory,
        graphs: DecoderCudaGraphs,
        inputs: DecoderInputPreparer,
        forward_warmup: ForwardWarmup,
        torch_compile_bypass: Callable[[], contextlib.AbstractContextManager[None]],
        context_warmups_supported: bool,
        eager_workspace_reclaimable: bool,
        warmup_inputs: torch.Tensor | None = None,
        context_logits_heads: tuple[LMHead, ...] = (),
    ) -> None:
        self._config = config
        self.mapping = mapping
        self.dist = dist
        self.model = model
        self.sparse_attention_config = sparse_attention_config
        self._warmup_timer = warmup_timer
        self._metrics = metrics
        self._agreement = agreement
        self._metadata = metadata
        self._dummy_requests = dummy_requests
        self._graphs = graphs
        self._inputs = inputs
        self._forward_warmup = forward_warmup
        self._warmup_inputs = warmup_inputs
        self._torch_compile_bypass = torch_compile_bypass
        # Warmups that synthesize context batches.
        self._context_warmups_supported = context_warmups_supported
        self._eager_workspace_reclaimable = eager_workspace_reclaimable
        # Heads that project context logits eagerly; their workspaces are
        # reserved during warmup.
        self._context_logits_heads = context_logits_heads
        # Token shape of the last autotuner warmup that ran a forward pass.
        self._completed_autotuner_warmup_num_tokens: int | None = None
        # The model's context warmup shapes (``warmup_context_tokens``) a warmup pass ran.
        self._completed_model_context_shapes: set[tuple[int, int]] = set()
        self._prims_ts_dense_mla_warmup = PrimsTSDenseMlaWarmup()

    @property
    def guided_decoder(self) -> CapturableGuidedDecoder | None:
        return self._inputs.guided_decoder

    def run(self, resource_manager: ResourceManager) -> EagerWorkspaceReclaimer | None:
        """Warm up and capture graphs; return the eager workspace reclaimer to serve with."""
        from tensorrt_llm._torch.modules.low_m_gemm import release_mma_staging_buffers

        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        # Warm here, not in AllReduce.__init__, to scope it to the LLM executor's graph capture.
        warmup_named_allreduce_topologies(self.model)
        # Retain a partial summary when a phase raises. The memory-profiling warmup is
        # KernelBuilder's build mode: as calls reach new shapes, ops build their kernels on
        # worker processes before they go on, and the workers stop when the pass ends.
        try:
            with (
                self._warmup_timer,
                KernelBuilder.get().warmup_pass(self._warmup_timer.purpose),
            ):
                return self._warmup_scheduled(resource_manager, kv_cache_manager)
        finally:
            # Serving runs on the executor's worker thread, whose padded low-M GEMM launches stage
            # their rows in buffers of its own: free the ones the warmup forwards left on this thread.
            release_mma_staging_buffers()

    def rehearse(self, resource_manager: ResourceManager) -> None:
        """The forwards of the rehearsal's batches (``_rehearsal_configs``), run eagerly in the
        autotuner's build state on whatever weights the model holds, inside the caller's
        KernelBuilder rehearsal.

        They supply the largest shapes: each op the forwards reach sweeps its own shapes
        down from them, and an op that tunes queues the builds its tuning will time.
        Every rank calls it. Its requests are released and its workspaces freed.

        First it queues the builds of the kernels two of the warmup's prewarms load, which,
        like those prewarms, need no forward: the sampling kernels and the MiniMax-M3 MSA
        indexer's KV-split proxy variants.
        """
        queue_sampling_module_build()
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        if kv_cache_manager is None:
            return
        _queue_minimax_m3_msa_indexer_builds(self, kv_cache_manager)
        if not self._context_warmups_supported or self.mapping.cp_size > 1:
            return
        if self._config.enable_autotuner:
            # The MXFP8 methods dispatch as the autotuner warmup will tune them.
            _select_mxfp8_methods(self)
        warmup_configs, _ = _autotuner_warmup_configs(
            self, resource_manager, _autotuner_warmup_mode(self)
        )
        warmup_configs = _rehearsal_configs(self, warmup_configs)
        from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner

        try:
            # force_eager: no torch.compile traces, whole-model or op-level. Window
            # requests come from plain memory, so the NCCL window pool grows only with
            # the warmup that sizes it, not with these eager forwards' buffers too.
            with (
                torch.inference_mode(),
                torch.compiler.set_stance("force_eager"),
                self._torch_compile_bypass(),
                nccl_window_allocation_suppressed(),
                self._graphs.no_cuda_graph(),
                build_kernels(),
            ):
                for num_tokens, num_gen_requests in warmup_configs:
                    self._rehearse_batch(resource_manager, num_tokens, num_gen_requests)
        except BaseException:
            self._reset_moe_alltoall_state()
            raise
        finally:
            torch.cuda.synchronize()
            MoERunner.clear_all_workspaces()
            clear_memory_buffers()
            gc.collect()
            torch.cuda.empty_cache()

    def _rehearse_batch(
        self, resource_manager: ResourceManager, num_tokens: int, num_gen_requests: int
    ) -> None:
        """One forward of the rehearsal, on a batch as the autotuner warmup builds it."""
        warmup_request = self._dummy_requests.create_warmup_request(
            resource_manager, num_tokens, num_gen_requests
        )
        with self._dummy_requests.release_batch_context(warmup_request, resource_manager) as batch:
            if not self._agreement.should_run_warmup_batch(
                batch,
                num_tokens,
                f"rehearsal, num_tokens={num_tokens}, num_gen_requests={num_gen_requests}",
            ):
                return
            with self._warmup_timer.phase(
                f"rehearsal shape num_tokens={num_tokens}, num_gen_requests={num_gen_requests}",
                record=False,
                log_start=True,
            ):
                with discard_nccl_window_tensor_outputs(
                    (getattr(self, "_warmup_inputs", None), batch)
                ):
                    self._forward_warmup(
                        batch,
                        resource_manager,
                        enable_spec_decode=self._config.is_spec_decode,
                        runtime_draft_len=get_static_draft_len(self._config.spec_config),
                    )
                torch.cuda.synchronize()

    def _get_max_shape_warmup_requests(
        self, resource_manager: ResourceManager
    ) -> list[tuple[int, int]]:
        """
        Returns warmup configs covering the maximum context and generation shapes.

        A context-only KV cache cannot hold generation rows, so it gets the context shape only.
        """

        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        token_num_upper_bound = min(
            self._config.max_num_tokens,
            self._config.max_batch_size * (self._config.max_seq_len - 1),
        )
        curr_max_num_tokens = kv_cache_manager.get_num_available_tokens(
            token_num_upper_bound=token_num_upper_bound,
            max_num_draft_tokens=self._config.original_max_draft_len,
        )
        max_batch_size = min(
            self._config.max_batch_size,
            curr_max_num_tokens
            // (1 + self._config.max_draft_loop_tokens)
            // self._config.max_beam_width,
        )

        warmup_requests_configs = [(curr_max_num_tokens, 0)]  # max_num_tokens, pure context
        if not is_context_only_kv_cache(kv_cache_manager):
            # max_batch_size, pure generation
            warmup_requests_configs.append((max_batch_size, max_batch_size))

        return warmup_requests_configs

    def _get_full_general_warmup_requests(
        self, resource_manager: ResourceManager
    ) -> list[tuple[int, int]]:
        """
        Returns the ordered warmup configs for torch.compile specialization.

        Covers 1-token (0-1 graph specialization), max-shape (best triton autotuning),
        and small-context (2-token path) cases.
        """
        max_configs = self._get_max_shape_warmup_requests(resource_manager)
        # Specialize for 1 token pure ctx and pure gen (no gen on a context-only cache)
        one_token_configs = [(1, 0)]
        if not is_context_only_kv_cache(
            resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
        ):
            one_token_configs.append((1, 1))
        # Small ctx specialization
        small_ctx_configs = [(2, 0)]

        # Ordering matters for torch.compile graph specialization:
        # 1-token first to capture the 0→1 transition graph; max-shape next to seed
        # triton autotuning with the largest inputs; 2-token last for the small-ctx path.
        warmup_configs = one_token_configs + max_configs + small_ctx_configs
        # Deduplicate the warmup_configs while keeping the order.
        return list(dict.fromkeys(warmup_configs))

    def _generation_warmup_shapes(
        self, warmup_requests_configs: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Keeps the warmup shapes that build no context request.

        Each shape is ``(num_tokens, num_gen_requests)``. A generation request
        takes ``1 + max_total_draft_tokens`` tokens and only the tokens beyond
        those become context requests, so a shape with generation requests and
        no more tokens than they take is a pure-generation batch. Kept shapes
        are restated as their generation tokens and deduplicated, in order.
        """
        tokens_per_gen_request = 1 + self._config.max_total_draft_tokens
        shapes = [
            (num_gen_requests * tokens_per_gen_request, num_gen_requests)
            for num_tokens, num_gen_requests in warmup_requests_configs
            if num_gen_requests > 0 and num_tokens <= num_gen_requests * tokens_per_gen_request
        ]
        return list(dict.fromkeys(shapes))

    def _warmup_scheduled(
        self, resource_manager: ResourceManager, kv_cache_manager
    ) -> EagerWorkspaceReclaimer | None:
        """Body of ``warmup`` for the scheduled (KV-cache-backed) path."""
        # Ahead of the legacy early returns below: only the advanced-sampling
        # CUDA graph capture pass exercises the non-greedy sampler, so with
        # cuda_graph_config=None flashinfer's sampling kernels would be
        # JIT-built mid-serving.
        with self._warmup_timer.phase(
            "sampling_module_prewarm", metrics=self._metrics, metric_name="sampling_warmup_seconds"
        ):
            warmup_sampling_module()
            if self._config.max_beam_width > 1:
                warmup_topk_module()
            for head in self._context_logits_heads:
                head.prepare_context_logits_workspace()
            self._prewarm_engram_kernels(kv_cache_manager)
            self._prewarm_csa2_sparse_indexer(kv_cache_manager)
            self._prewarm_minimax_m3_msa_indexer(kv_cache_manager)

        if kv_cache_manager is None:
            logger.info("Skipping warm up as no KV Cache manager allocated.")
            return

        # The lifetime of model engine and kv cache manager can be different.
        # Reset the global cuda graph dummy requests in warmup.
        self._graphs.reset_padding_dummies()

        if self.mapping.cp_size > 1:
            cp_type = self.mapping.cp_config.get("cp_type", None)
            if cp_type != CpType.HELIX:
                logger.info(
                    f"[ModelEngine::warmup] Skipping warmup for cp_type: {None if cp_type is None else cp_type.name}."
                )
                return

        # Create AutoTuner singleton in eager context before any compiled forward.
        # Otherwise the first get() can happen inside torch.compile tracing and
        # trigger non-traceable code (time.time(), torch.cuda.*) in the cache.
        AutoTuner.get()

        # ``guided_decoder`` is installed only on the last pipeline rank, so
        # this predicate is not rank-uniform on its own. Agree it before it
        # gates either the attention or the general phase.
        can_run_general_warmup = self._agreement.agree_flag(
            self._context_warmups_supported
            and not self.mapping.has_cp_helix()
            and self.guided_decoder is None
            and not kv_cache_manager.keeps_recurrent_state
        )
        # Helix ranks on a disaggregated generation server and decode-only
        # workers never run a context batch, so every phase below warms up
        # pure-generation shapes only. Aggregated Helix ranks prefill too. All
        # follow from the configuration, so every rank takes the same branch.
        generation_only = _generation_only(self)
        # A capturable guided decoder rules out the general warmup's generation
        # requests only: the autotuner below runs its context step with the
        # decoder installed. Run the context requests anyway, so that the
        # autotuner's max-token step is not the engine's first forward (with
        # the buffers it allocates lazily) and runs after the release below,
        # as it does without guided decoding.
        can_run_context_warmup = can_run_general_warmup or self._agreement.agree_flag(
            self._context_warmups_supported
            and not generation_only
            # Aggregated Helix warms prefill in the autotuner warmup instead.
            and not self.mapping.has_cp_helix()
            and not kv_cache_manager.keeps_recurrent_state
        )
        model_context_shapes = self._model_context_warmup_shapes(generation_only, kv_cache_manager)

        log_mem_snapshot("warmup/before_warmup")
        with self._warmup_timer.phase("fmha_module_prewarm"):
            self._prewarm_fmha_libraries(kv_cache_manager)
        # Compile the DSv4 indexer-Q CuTe DSL kernels before the first
        # collective-bearing forward, so their JIT cost is not charged against the
        # MoE all-to-all completion-flag deadline.
        with self._warmup_timer.phase("cute_dsl_indexer_q"):
            self._prewarm_cute_dsl_indexer_q()
        log_mem_snapshot("warmup/after_cute_dsl_indexer_q")
        with self._warmup_timer.phase("throwaway_topk"):
            self._prewarm_throwaway_topk(kv_cache_manager)
        # Same for the decode kernels a model JIT-compiles on first use and no warmup forward
        # reaches with every variant (e.g. Kimi-K3's attention-residual kernels).
        with self._warmup_timer.phase("model_decode_kernels"):
            self._prewarm_model_decode_kernels(kv_cache_manager)
        with self._warmup_timer.phase("prims_ts_sparse_mla"):
            self._prewarm_prims_ts_sparse_mla(resource_manager, kv_cache_manager)
        if self._context_warmups_supported:
            with (
                self._warmup_timer.phase(
                    "attention_jit", metrics=self._metrics, metric_name="attention_warmup_seconds"
                ),
                self._torch_compile_bypass(),
            ):
                self._run_attention_warmup(
                    resource_manager,
                    (can_run_general_warmup or bool(model_context_shapes)) and not generation_only,
                    (can_run_context_warmup or bool(model_context_shapes)) and not generation_only,
                )

        if can_run_context_warmup:
            # Specialize torch.compile graphs across the key input shapes before CUDA graph capture.
            with self._warmup_timer.phase(
                "general", metrics=self._metrics, metric_name="general_warmup_seconds"
            ):
                warmup_requests_configs = self._get_full_general_warmup_requests(resource_manager)
                if generation_only:
                    warmup_requests_configs = self._generation_warmup_shapes(
                        warmup_requests_configs
                    )
                elif not can_run_general_warmup:
                    warmup_requests_configs = [
                        (num_tokens, num_gen_tokens)
                        for num_tokens, num_gen_tokens in warmup_requests_configs
                        if num_gen_tokens == 0
                    ]
                warmup_requests_configs = self._agreement.agree_shapes(warmup_requests_configs)
                # Currently graph has not been captured, disable cuda graph for this warmup.
                with self._graphs.no_cuda_graph():
                    self._general_warmup(resource_manager, warmup_requests_configs)
                    # Release C++ MoE workspace buffers so the autotuner can
                    # reclaim the memory.  They will be re-allocated on next use.
                    from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner

                    MoERunner.clear_all_workspaces()
                    # Clear Cache now as autotuner may use additional memory.
                    # Memory pool will be warmed up later.
                    gc.collect()
                    torch.cuda.empty_cache()

        if self._context_warmups_supported:
            with (
                self._warmup_timer.phase(
                    "autotuner", metrics=self._metrics, metric_name="autotuner_warmup_seconds"
                ),
                self._torch_compile_bypass(),
            ):
                self._run_autotuner_warmup(resource_manager, mode=_autotuner_warmup_mode(self))
            log_mem_snapshot("warmup/after_autotuner")
            # Pre-JIT Mamba SSD multi-seq + HAS_INITSTATES=True Triton kernels
            # for Mamba hybrid models. Runs regardless of enable_autotuner,
            # since a cache that keeps recurrent state skips _general_warmup
            # and the default autotuner shape is single-seq / no-initstates.
            # Safe no-op for non-Mamba models. It runs context requests, which
            # a generation-only worker never serves.
            if not generation_only:
                with (
                    self._warmup_timer.phase(
                        "mamba_hybrid",
                        metrics=self._metrics,
                        metric_name="mamba_hybrid_warmup_seconds",
                    ),
                    self._torch_compile_bypass(),
                ):
                    self._run_mamba_hybrid_warmup(resource_manager)
                log_mem_snapshot("warmup/after_mamba_hybrid")
            # Release the autotuner's exploration-mode intermediates. The
            # exploration leftovers are pure waste that hide tens of GiB from
            # non-torch allocators (cuBLAS handle workspace, UCX/NIXL,
            # NVSHMEM).
            gc.collect()
            torch.cuda.empty_cache()
        if model_context_shapes:
            with self._warmup_timer.phase("model_context_rows"):
                self._run_model_context_warmup(resource_manager, model_context_shapes)
            log_mem_snapshot("warmup/after_model_context_rows")
        with self._warmup_timer.phase("lowm_mma_row_buckets"):
            self._prewarm_lowm_mma_row_buckets()
        with self._warmup_timer.phase("fp8_low_m_gemms"):
            self._prewarm_fp8_low_m_gemms()
        if self._config.is_spec_decode:
            with self._warmup_timer.phase("spec_step_copies"):
                self._prewarm_spec_step_copies()
        with self._warmup_timer.phase("cuda_graph_capture"):
            # KV-cache estimation always uses both passes, so the KV-cache size ignores the switch.
            self._graphs.warmup_and_capture(
                resource_manager,
                allow_single_pass=not getattr(kv_cache_manager, "is_estimating_kv_cache", False),
            )
        log_mem_snapshot("warmup/after_cuda_graph_capture")
        with self._warmup_timer.phase("prims_ts_dense_mla_prewarm"):
            self._prims_ts_dense_mla_warmup.run(
                self.model,
                self._metadata.attn_metadata,
                max_batch_size=self._config.max_batch_size,
                max_num_tokens=self._config.max_num_tokens,
                max_seq_len=self._config.max_seq_len,
            )
        # Pre-compile DeepGEMM paged_mqa_logits_metadata for every 32-aligned
        # batch bucket the runtime can produce (max_batch_size scaled by the
        # MTP / DSL expansion factor when applicable). CUDA-graph warmup only
        # exercises the batch sizes in cuda_graph_batch_sizes, which round
        # up to a subset of buckets; any inference iter whose
        # context_lens.size(0) lands on an uncovered bucket triggers an
        # nvcc-driven JIT compile (~3s stall inside _prepare_inputs) on
        # first touch. Pre-touching every bucket funnels that cost into
        # warmup. No-op on non-DSA models.
        # Both DSA hooks read attn_metadata, which only a warmup forward
        # creates; build it when every forward above was skipped.
        with self._warmup_timer.phase("dsa_prewarm"):
            self._ensure_dsa_attn_metadata_for_warmup(resource_manager)
            if getattr(self._inputs, "_dspark_confidence_enabled", False):
                self._metadata._warmup_dspark_ragged_compressor_metadata()
            with timing_metric("dg_paged_mqa_warmup_seconds", self._metrics):
                self._warmup_dg_paged_mqa_logits_metadata()
            log_mem_snapshot("warmup/after_dg_paged_mqa_logits_metadata")
            with timing_metric("cute_dsl_radix_topk_warmup_seconds", self._metrics):
                self._warmup_cute_dsl_radix_topk()
            self._warmup_cute_dsl_paged_mqa_logits()
        log_mem_snapshot("warmup/after_cute_dsl_radix_topk")
        if can_run_general_warmup:
            # Pre-populate the memory pool with max-shape allocations to reduce
            # fragmentation at runtime.
            with (
                self._warmup_timer.phase(
                    "memory_pool_prepop",
                    metrics=self._metrics,
                    metric_name="memory_pool_prepopulation_seconds",
                ),
                self._torch_compile_bypass(),
            ):
                warmup_requests_configs = self._get_max_shape_warmup_requests(resource_manager)
                if generation_only:
                    warmup_requests_configs = self._generation_warmup_shapes(
                        warmup_requests_configs
                    )
                self._general_warmup(resource_manager, warmup_requests_configs)
            log_mem_snapshot("warmup/after_memory_pool_prepop")

        # Allocate the CUDA graph padding dummies now, while the KV cache is
        # empty. Waiting for the first padded step can race KV saturation:
        # once the cache is full, the lazy allocation in _get_padded_batch
        # fails every step and padded batches silently run eager.
        if getattr(kv_cache_manager, "context_swa_layer_limit", None) is None:
            with self._warmup_timer.phase("preallocate_padding_dummies"):
                self._graphs.preallocate_padding_dummies(resource_manager)
        log_mem_snapshot("warmup/after_preallocate_padding_dummies")

        # If this is a BOLT-instrumented build (the profile-gen job sets
        # TLLM_BOLT_CLEAR_COUNTERS=1), reset the instrumentation counters now
        # that all startup JIT/autotune/graph-capture is done, so the emitted
        # .fdata reflects steady-state serving only. No-op on normal builds.
        from tensorrt_llm._torch.bolt_profiling import maybe_bolt_clear_counters

        maybe_bolt_clear_counters()

        return self._freeze_eager_workspace_floor()

    def _freeze_eager_workspace_floor(self) -> EagerWorkspaceReclaimer | None:
        if not self._eager_workspace_reclaimable:
            return None
        if os.environ.get("TRTLLM_RECLAIM_WORKSPACE", "1") == "0":
            return None
        metadata = self._metadata.attn_metadata
        if (
            self._config.is_spec_decode
            or self.mapping.cp_size != 1
            or self.sparse_attention_config is not None
            or self._config.torch_compile_enabled
            or self._graphs.breakable_cuda_graph_runner is not None
        ):
            logger.info(
                "Eager workspace reclamation is disabled for speculative, "
                "CP, sparse, compiled, or breakable-graph models"
            )
            return None
        if (
            type(metadata) is not TrtllmAttentionMetadata
            or not metadata.workspace_reclaimable
            or metadata.workspace is None
            or metadata.workspace.untyped_storage().nbytes() == 0
        ):
            logger.info("Eager workspace reclamation requires warmup of pure fallback scratch")
            return None
        return EagerWorkspaceReclaimer(metadata)

    def _warmup_dg_paged_mqa_logits_metadata(self) -> None:
        """Pre-compile DeepGEMM's `get_paged_mqa_logits_metadata` helper for
        every 32-aligned batch bucket the runtime can produce.

        DSA's `Indexer.prepare_scheduler_metadata` calls
        `deep_gemm.get_paged_mqa_logits_metadata(context_lens, block_kv,
        num_sms)` inside `_prepare_inputs` every iteration. The underlying
        kernel is templated on `<kAlignedBatchSize, split_kv, num_sms>`
        where `kAlignedBatchSize = align(context_lens.size(0), 32)` and
        `split_kv` / `num_sms` are fixed for a given (block_kv, device).
        deep_gemm's Python-side JIT compiles a fresh cubin (spawning
        nvcc/cicc/ptxas, ~3s on GB300) the first time each `aligned_bs`
        is requested. CUDA-graph warmup exercises only the batch sizes in
        `cuda_graph_batch_sizes`, which round up to a subset of the 32-
        aligned buckets; every uncovered bucket that the inference
        workload later touches produces a 3s stall on that iteration.
        Pre-touching every bucket here funnels those compiles into the
        deterministic warmup phase.

        `context_lens.size(0)` is not always `num_generations`. For MTP
        with `use_expanded_buffers_for_mtp=True` the expanded call passes
        `num_generations * (1 + max_draft_tokens)`. For DSL expansion the
        call passes `num_generations * dsl_expand_factor`, where
        `dsl_expand_factor = next_n // eff` (`eff in kernel_atoms`, see
        `_pick_dsl_expand` in `dsa.py`); its worst case is
        `next_n = 1 + max_draft_tokens` when `eff == 1`. Reading the
        current `dsl_expand_factor` off the metadata would under-estimate
        the eventual max (it defaults to 1 before any prepare() has run,
        and per-iter picks can differ across iters when CUDA graph is
        off), so we use the static upper bound `1 + max_draft_tokens`
        for both expansion paths. Bucket range is also scaled by
        `max_beam_width` as a defense-in-depth ceiling for future beam
        support (no-op today — DSA does not use beam). No-op on non-DSA
        models.

        Best-effort: per-bucket JIT failures are logged and skipped so a
        single broken bucket does not abort PyExecutor startup.
        """
        attn_meta = self._metadata.attn_metadata
        if attn_meta is None:
            return
        try:
            from tensorrt_llm._torch.attention.backends.sparse.dsa import (
                _DG_SCHEDULE_BLOCK_KV,
                DSAtrtllmAttentionMetadata,
            )
        except ImportError:
            return
        if not isinstance(attn_meta, DSAtrtllmAttentionMetadata):
            return
        try:
            from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
        except ImportError:
            logger.info(
                "[DG warmup] deep_gemm.get_paged_mqa_logits_metadata not "
                "available; skipping paged_mqa_logits_metadata prewarm."
            )
            return

        num_sms = attn_meta.num_sms
        max_bs = max(1, int(self._config.max_batch_size))
        beam_width = max(1, self._config.max_beam_width)
        # Static upper bound on the row-count multiplier applied to
        # `context_lens`. Both MTP-expanded and DSL-expanded call sites
        # are bounded above by `(1 + max_draft_tokens)`; see the
        # docstring for why we don't read the runtime `dsl_expand_factor`
        # here.
        max_draft_tokens = int(getattr(attn_meta, "max_draft_tokens", 0) or 0)
        expands_batch = getattr(attn_meta, "use_expanded_buffers_for_mtp", False) or getattr(
            attn_meta, "expand_for_dsl", False
        )
        expand_factor = 1 + max_draft_tokens if expands_batch else 1
        max_aligned = ((max_bs * beam_width * expand_factor + 31) // 32) * 32
        buckets = list(range(32, max_aligned + 32, 32))
        logger.info(
            f"[DG warmup] Pre-compiling paged_mqa_logits_metadata for "
            f"{len(buckets)} aligned batch buckets up to {max_aligned} "
            f"(block_kv={_DG_SCHEDULE_BLOCK_KV}, num_sms={num_sms}, "
            f"max_bs={max_bs}, beam_width={beam_width}, "
            f"expand_factor={expand_factor})"
        )
        for aligned_bs in buckets:
            # Kernel scans `context_lens` and prefix-sums schedules; a
            # zero-filled 2D tensor of shape (aligned_bs, 1) is enough to
            # trigger dispatch and compile — the metadata output is
            # discarded.
            dummy = torch.zeros(aligned_bs, 1, dtype=torch.int32, device="cuda")
            try:
                _ = get_paged_mqa_logits_metadata(dummy, _DG_SCHEDULE_BLOCK_KV, num_sms)
            except RuntimeError as e:
                # Narrow to RuntimeError so signature drifts in
                # get_paged_mqa_logits_metadata (TypeError / ValueError)
                # surface loudly instead of silently degrading perf.
                logger.warning(
                    f"[DG warmup] paged_mqa_logits_metadata prewarm failed "
                    f"for aligned_bs={aligned_bs} "
                    f"(block_kv={_DG_SCHEDULE_BLOCK_KV}, num_sms={num_sms}); "
                    f"skipping bucket. {type(e).__name__}: {e}"
                )
        torch.cuda.synchronize()

    def _prewarm_fmha_libraries(self, kv_cache_manager: KVCacheManager | KVCacheManagerV2) -> None:
        """Build eligible FMHA modules before the first warmup forward.

        flashinfer builds the module on first use, and MPI workers keep a
        flashinfer workspace per process by default, so every rank builds its
        own copy. Under pipeline parallelism the first warmup forward reaches
        the ranks one after another, so builds left to that forward run in turn
        and startup grows with the pipeline depth. Building here lets the ranks
        build at the same time. Without pipeline parallelism there is nothing
        to overlap. Library-specific hooks decide static layer eligibility.
        """
        if self.mapping.pp_size == 1:
            return
        from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPrewarmConfig

        config = FmhaPrewarmConfig(
            dtype=self._config.dtype,
            kv_cache_dtype=kv_cache_manager.dtype,
            tokens_per_block=kv_cache_manager.tokens_per_block,
            extra_tokens_per_block=frozenset(
                getattr(kv_cache_manager, "trtllm_gen_extra_tokens_per_block", ())
            ),
            context=not self.mapping.has_cp_helix()
            and not is_decode_only(self.sparse_attention_config),
            generation=not is_context_only_kv_cache(kv_cache_manager),
            helix=self.mapping.has_cp_helix(),
        )
        attempted: set[type[Fmha]] = set()
        for module in self.model.modules():
            # Locality follows retained projection weights, including models
            # that do not set _weights_removed. Attention backends are plain
            # attributes, so inspect them without assuming a wrapper or name
            # (Attention.attn, MLA.mqa/mha, cross or custom attention).
            if not any(True for _ in module.parameters()):
                continue
            for backend in vars(module).values():
                if isinstance(backend, TrtllmAttention):
                    backend.prewarm_fmha(config, attempted)

        # Eligibility and build success may differ across TP peers. Every peer
        # meets here before a forward can start a collective's timeout clock.
        if self.mapping.tp_size > 1 and self.dist is not None:
            self.dist.tp_allgather(1)

    def _prewarm_cute_dsl_indexer_q(self) -> None:
        """Pre-compile the DSv4 indexer-Q CuTe DSL kernels, then barrier.

        Runs before any collective-bearing forward so this op's first-touch
        ``cute.compile`` is not charged against the MoE all-to-all
        completion-flag deadline. It is a partial mitigation only: other
        first-touch compiles remain inside collective-bearing forwards, and some
        sit on the all-to-all path itself and cannot be pre-compiled this way.
        The warmup MoE communication timeout (see ``moe_comm_timeout_guard.py``)
        covers the general case.

        Only the fallback tactics are compiled -- what an eager, cache-miss
        forward selects. The runner's kernel cache key excludes m/n/k, so one
        compile per tactic covers every shape. Uses the real module and weights,
        so it cannot drift from what the model runs.

        No-op unless this rank holds the weights of a DSv4 indexer; only an
        indexer whose Q projection takes the fused CuTe DSL path is compiled.
        See nvbugs/6482566.
        """
        try:
            from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4Indexer
        except ImportError:
            return

        # Under pipeline parallelism the layers of other stages keep their
        # modules but not their parameters, so require the wq_b weight itself.
        local_indexers = [
            m
            for m in self.model.modules()
            if isinstance(m, DeepseekV4Indexer)
            and getattr(getattr(m, "wq_b", None), "weight", None) is not None
        ]
        if not local_indexers:
            return

        indexer = next(
            (m for m in local_indexers if m._is_fused_project_mxfp4_enabled(torch.bfloat16)),
            None,
        )
        compiled = 0
        if indexer is not None:
            weight = indexer.wq_b.weight
            # _fallback_tactic() branches on m at 4 and 8, so these three token
            # counts cover every fallback tactic it can return.
            with torch.inference_mode():
                for num_tokens in (4, 8, 16):
                    try:
                        qr = torch.zeros(
                            (num_tokens, weight.shape[1]),
                            dtype=torch.bfloat16,
                            device=weight.device,
                        )
                        position_ids = torch.zeros(
                            (num_tokens,), dtype=torch.int32, device=weight.device
                        )
                        indexer._project_and_quantize_q(qr, position_ids)
                        compiled += 1
                    except Exception as e:
                        # A prewarm miss only defers this compile to the first
                        # forward that needs it, so it must not fail startup.
                        logger.warning(
                            f"indexer-Q CuTe DSL prewarm skipped for {num_tokens} "
                            f"tokens. {type(e).__name__}: {e}"
                        )
            torch.cuda.synchronize()

        # Hold the TP group here until its slowest rank has finished these
        # compiles, so they add no skew between TP peers at the first MoE
        # all-to-all dispatch. Whether a rank enters depends only on the model
        # layout, not on the rank-local fused-path check above, so the whole TP
        # group always enters together.
        if self.mapping.tp_size > 1 and self.dist is not None:
            self.dist.tp_allgather(1)
        if compiled:
            logger.info(f"indexer-Q CuTe DSL prewarm complete ({compiled}/3 token counts)")

    def _prewarm_throwaway_topk(self, kv_cache_manager) -> None:
        """Build the opt-in fused DSA indexer + Top-K runner (``TRTLLM_THROWAWAY_TOPK=1``), then
        barrier.

        The runner JIT-compiles its kernels and allocates its workspace on first use, and no
        warmup forward has the context to reach the min-context gate that routes a prefill chunk
        to it, so the first long request would compile inline -- under attention TP on each rank
        at a different chunk, since every rank gates on its own query rows. Whether a rank enters
        the barrier depends only on the environment, so the whole group enters together.
        """
        from tensorrt_llm._torch.attention.backends.sparse.dsa.throwaway_topk import (
            throwaway_topk_requested,
        )

        if not throwaway_topk_requested():
            return
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer

        # Under pipeline parallelism the layers of other stages keep their modules but not their
        # parameters; build runners only for the indexers this rank runs.
        indexers = [
            m
            for m in self.model.modules()
            if isinstance(m, Indexer)
            and m._use_throwaway_topk
            and getattr(getattr(m, "wq_b", None), "weight", None) is not None
        ]
        device = torch.device("cuda", torch.cuda.current_device())
        ready = False
        start = time.perf_counter()
        with torch.inference_mode():
            for indexer in indexers:
                try:
                    ready = (
                        indexer.prewarm_throwaway_topk(kv_cache_manager.max_seq_len, device)
                        or ready
                    )
                except Exception as e:
                    # A prewarm miss only defers the compile to the first chunk that needs it,
                    # so it must not fail startup.
                    logger.warning(f"Throwaway Top-K prewarm skipped. {type(e).__name__}: {e}")
                    break
        torch.cuda.synchronize()
        _gather_prewarm_errors(self.dist, self.mapping)
        if ready:
            logger.info(f"Throwaway Top-K prewarm complete ({time.perf_counter() - start:.1f} s)")

    def _prewarm_lowm_mma_row_buckets(self) -> None:
        """Compile the row buckets of the low-M MMA GEMMs the warmup forwards ran eagerly, then
        barrier.

        Eager forwards run these GEMMs on their row count rounded up to a bucket
        (``low_m_gemm._MMA_ROW_BUCKETS``), and the warmup forwards reach only the buckets of their
        own row counts. Runs before CUDA graph capture, so that a capture outside the decode graphs
        finds its buckets compiled. The buckets stop at the one that holds
        ``_eager_gemm_max_rows`` (all of them without a bound). The TP group is held until its
        slowest rank has finished: the GEMMs a rank ran eagerly, and so its compiles, can differ
        between ranks.
        """
        from tensorrt_llm._torch.modules.low_m_gemm import prewarm_mma_row_buckets

        start = time.perf_counter()
        compiled = gemms = 0
        try:
            compiled, gemms = prewarm_mma_row_buckets(
                _eager_gemm_max_rows(self._config, self.mapping)
            )
        except Exception as e:
            # A prewarm miss only defers a compile to the first call that needs it, so it must not
            # fail startup; the rank still meets its peers below.
            logger.warning(f"Low-M MMA GEMM row-bucket prewarm stopped. {type(e).__name__}: {e}")
        if self.dist is not None:
            if self.mapping.cp_size > 1:
                self.dist.tp_cp_allgather(1)
            elif self.mapping.tp_size > 1:
                self.dist.tp_allgather(1)
        if compiled:
            logger.info(
                f"Low-M MMA GEMM row-bucket prewarm complete ({compiled} kernels for {gemms} GEMMs, "
                f"{time.perf_counter() - start:.1f} s)"
            )

    def _prewarm_fp8_low_m_gemms(self) -> None:
        """Compile the FP8 block-scale low/mid-M GEMM kernels eager forwards of the model's
        linears run, then barrier.

        ``trtllm::fp8_block_scale_low_m_gemm`` compiles a kernel per tactic, which it picks by the
        row count, on the first call that needs it, and the warmup forwards reach few row counts.
        Rows stop at ``_eager_gemm_max_rows``. Runs after the autotuner: rows a linear's tuned
        small-M race takes never reach this GEMM unless torch.compile traces the forward. The TP
        group is held until its slowest rank has finished.
        """
        from tensorrt_llm._torch.modules.linear import prewarm_fp8_low_m_gemms

        start = time.perf_counter()
        compiled = shapes = 0
        try:
            compiled, shapes = prewarm_fp8_low_m_gemms(
                self.model,
                _eager_gemm_max_rows(self._config, self.mapping),
                small_m_race=not self._config.torch_compile_enabled,
            )
        except Exception as e:
            # A prewarm miss only defers a compile to the first call that needs it, so it must not
            # fail startup; the rank still meets its peers below.
            logger.warning(f"FP8 low-M GEMM prewarm stopped. {type(e).__name__}: {e}")
        if self.dist is not None:
            if self.mapping.cp_size > 1:
                self.dist.tp_cp_allgather(1)
            elif self.mapping.tp_size > 1:
                self.dist.tp_allgather(1)
        if compiled:
            logger.info(
                f"FP8 low-M GEMM prewarm complete ({compiled} kernels for {shapes} weight shapes, "
                f"{time.perf_counter() - start:.1f} s)"
            )

    def _prewarm_spec_step_copies(self) -> None:
        """Compile the speculative step's copy kernels (``spec_step_copies``).

        Each compiles once per process, and the overlap gather is first launched by the first decode step whose
        requests ran in the step before, which no warmup step is; without this, that served step pays the compile.
        """
        from tensorrt_llm._torch.kernels.spec_step_copies import op as spec_step_copies

        try:
            spec_step_copies.prewarm()
        except Exception as e:
            # A prewarm miss only defers a compile to the first launch that needs it, so it must not fail startup.
            logger.warning(f"spec_step_copies prewarm stopped. {type(e).__name__}: {e}")

    def _prewarm_model_decode_kernels(self, kv_cache_manager) -> None:
        """Call ``prewarm_decode_kernels`` on every module of the model that defines it, then
        barrier.

        The hook is ``prewarm_decode_kernels(max_num_tokens: int, verify_batches: bool) -> int``:
        JIT-compile the kernels the module's forwards of up to ``max_num_tokens`` tokens launch,
        and return how many it compiled. ``verify_batches`` is True when this worker runs
        speculative-decoding verify batches (a spec config and a cache that is not
        context-only). Served without CUDA graphs, the first decode steps would otherwise compile
        these inline while the peers wait in the first collective. A failed hook only logs: its
        compiles move to the first forward that needs them. Whether a rank enters depends only
        on the model's module classes, so every rank of the group reaches the barrier.
        """
        hooks = [
            (type(m).__name__, m.prewarm_decode_kernels)
            for m in self.model.modules()
            if callable(getattr(m, "prewarm_decode_kernels", None))
        ]
        if not hooks:
            return
        verify_batches = self._config.spec_config is not None and not is_context_only_kv_cache(
            kv_cache_manager
        )
        compiled = 0
        start = time.perf_counter()
        with torch.inference_mode():
            for name, hook in hooks:
                try:
                    compiled += hook(self._config.max_num_tokens, verify_batches)
                except Exception as e:
                    # A prewarm miss only defers these compiles to the first forward that
                    # needs them, so it must not fail startup.
                    logger.warning(f"{name} decode kernel prewarm skipped. {type(e).__name__}: {e}")
        torch.cuda.synchronize()
        # Hold the TP (x CP) group, as the indexer-Q prewarm does, so these compiles add no skew
        # between the peers of the first collective.
        _gather_prewarm_errors(self.dist, self.mapping)
        if compiled:
            logger.info(
                f"Decode kernel prewarm complete ({compiled} kernels, "
                f"{time.perf_counter() - start:.1f} s)"
            )

    def _model_context_warmup_shapes(
        self, generation_only: bool, kv_cache_manager: KVCacheManager | KVCacheManagerV2
    ) -> list[tuple[int, int]]:
        """The one-request context steps the model's modules ask the warmup to run, ``(num_tokens, 0)``, ascending.

        A module asks with ``warmup_context_tokens(max_num_tokens: int) -> Sequence[int]``: token counts whose
        context forwards together reach every kernel variant that the module's context forwards of up to
        ``max_num_tokens`` tokens select by their row count (the first token count of each row class). Where a
        module asks, the attention warmup also runs its context and mixed shapes, on a Mamba hybrid cache too.
        Empty where the worker serves no context step (generation-only, Helix context parallelism), and in the
        warmup of the KV-cache estimate: the final executor's warmup follows it, what these steps build lasts for
        the process, and a model may add memory-profiling work to the estimate's context steps. Whether a module
        asks depends only on the model's module classes, so every rank of the group takes the same branch.
        """
        hooks = [
            m.warmup_context_tokens
            for m in self.model.modules()
            if callable(getattr(m, "warmup_context_tokens", None))
        ]
        if not hooks or not self._agreement.agree_flag(
            self._context_warmups_supported
            and not generation_only
            and not self.mapping.has_cp_helix()
            and not getattr(kv_cache_manager, "is_estimating_kv_cache", False)
        ):
            return []
        max_num_tokens = self._config.max_num_tokens
        tokens = sorted(
            {
                int(num_tokens)
                for hook in hooks
                for num_tokens in hook(max_num_tokens)
                if 0 < int(num_tokens) <= max_num_tokens
            }
        )
        return self._agreement.agree_shapes([(num_tokens, 0) for num_tokens in tokens])

    def _run_model_context_warmup(
        self, resource_manager: ResourceManager, shapes: list[tuple[int, int]]
    ) -> None:
        """Run the model's context warmup shapes (``_model_context_warmup_shapes``) as eager context steps.

        Each shape runs once per process: what its forward builds (JIT kernels, compiled graphs) is
        process-wide, so a later warmup of this engine runs only the shapes no earlier one ran. Every rank
        records the same shapes, since the ranks run or skip each shape together.
        """
        pending = [shape for shape in shapes if shape not in self._completed_model_context_shapes]
        if pending:
            logger.info(
                f"Running model context warmup at {[num_tokens for num_tokens, _ in pending]} tokens"
            )
            self._general_warmup(
                resource_manager, pending, ran=self._completed_model_context_shapes
            )
        # Release what the forwards cached, as after the other warmups, so it does not inflate the
        # memory baseline.
        clear_memory_buffers()
        torch.cuda.empty_cache()

    def _prewarm_prims_ts_sparse_mla(
        self, resource_manager: ResourceManager, kv_cache_manager: KVCacheManager | KVCacheManagerV2
    ) -> None:
        """Prepare sparse MLA before forward using the target KV cache manager and
        any one-engine draft cache provided by the resource manager.
        """
        from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
            warmup_prims_ts_sparse_mla,
        )
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.metadata import (
            DeepseekV4TrtllmAttentionMetadata,
        )

        if not issubclass(
            self._config.attention_backend.Metadata, DeepseekV4TrtllmAttentionMetadata
        ):
            return
        try:
            with torch.inference_mode():
                metadata = self._metadata.setup_attention(
                    kv_cache_manager,
                    get_draft_kv_cache_manager(self._config.spec_config, resource_manager),
                )
                warmup_prims_ts_sparse_mla(self.model, metadata)
            torch.cuda.synchronize()
        except Exception as exc:
            # A CUDA error can also break the communicator. Preserve the original
            # failure for the executor's distributed warmup guard in that case.
            with contextlib.suppress(Exception):
                _gather_prewarm_errors(self.dist, self.mapping, f"{type(exc).__name__}: {exc}")
            raise
        for peer_error in _gather_prewarm_errors(self.dist, self.mapping):
            if peer_error is not None:
                raise RuntimeError(f"PrimTS sparse MLA warmup failed on a peer: {peer_error}")

    def _ensure_dsa_attn_metadata_for_warmup(self, resource_manager: ResourceManager) -> None:
        """Build the DSA attention metadata if no warmup forward created it, so
        the top-K pre-compile hooks still run (draft engine, guided decoder or
        context-only server without general warmup). No-op unless DSA."""
        if self._metadata.attn_metadata is not None:
            return
        try:
            from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        except ImportError:
            return
        metadata_cls = getattr(self._config.attention_backend, "Metadata", None)
        if metadata_cls is None or not issubclass(metadata_cls, DSAtrtllmAttentionMetadata):
            return
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        if kv_cache_manager is None:
            return
        self._metadata.setup_attention(
            kv_cache_manager, get_draft_kv_cache_manager(self._config.spec_config, resource_manager)
        )

    def _warmup_cute_dsl_radix_topk(self) -> None:
        """Pre-compile the DSA radix-filter CuTe DSL decode top-k for every
        cluster_size band during warmup, before serving.

        Captured geometries are already compiled by the warmup-step forwards;
        this fills in the bands the eager (non-captured) decode path can still
        hit (mixed prefill+decode batch, or cuda_graph disabled) so they do
        not pay a first-touch JIT stall on a live request. DSA-specific params
        live on the metadata, so delegate to it. No-op on non-DSA models.
        """
        attn_meta = self._metadata.attn_metadata
        if attn_meta is None:
            return
        try:
            from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        except ImportError:
            return
        if isinstance(attn_meta, DSAtrtllmAttentionMetadata):
            next_n = 1 + self._config.original_max_draft_len
            attn_meta.warmup_cute_dsl_radix_topk(next_n)
            if hasattr(attn_meta, "warmup_selfsampling_topk"):
                attn_meta.warmup_selfsampling_topk(
                    next_n, batch_sizes=self._config.cuda_graph_batch_sizes
                )

    def _warmup_cute_dsl_paged_mqa_logits(self) -> None:
        """Pre-compile the DSA indexer's CuTe DSL paged MQA logits kernel for every next_n split
        a decode step can take, before serving.

        The DSA metadata picks each step's split from its batch size and longest context, so a
        mixed or eager step whose shape no warmup forward had would compile its split on a live
        request. Every module that defines ``prewarm_cute_dsl_paged_mqa_logits(metadata, next_n,
        max_batch_size)`` (the DSA indexers) compiles the splits of the configured bounds; the
        layers share the kernels, so only the first one compiles. A failed prewarm only logs.
        No-op on non-DSA models.
        """
        attn_meta = self._metadata.attn_metadata
        if attn_meta is None:
            return
        try:
            from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        except ImportError:
            return
        if not isinstance(attn_meta, DSAtrtllmAttentionMetadata):
            return
        next_n = 1 + self._config.original_max_draft_len
        compiled = 0
        start = time.perf_counter()
        with torch.inference_mode():
            for module in self.model.modules():
                prewarm = getattr(module, "prewarm_cute_dsl_paged_mqa_logits", None)
                if not callable(prewarm):
                    continue
                try:
                    compiled += prewarm(attn_meta, next_n, self._config.max_batch_size)
                except (RuntimeError, ValueError) as e:
                    # A prewarm miss only defers the compile to the first step that needs it.
                    logger.warning(
                        f"{type(module).__name__} paged MQA logits prewarm skipped. "
                        f"{type(e).__name__}: {e}"
                    )
                    break
        if compiled:
            logger.info(
                f"CuTe DSL paged MQA logits prewarm complete ({compiled} kernels, "
                f"{time.perf_counter() - start:.1f} s)"
            )

    def _general_warmup(
        self,
        resource_manager: ResourceManager,
        warmup_requests_configs: list[tuple[int, int]],
        ran: set[tuple[int, int]] | None = None,
    ) -> None:
        """
        Runs forward passes for each config in warmup_requests_configs.

        Serves both torch.compile graph specialization and memory pool pre-population.
        ``ran``, when given, receives every config whose forward ran.
        """
        # Disable CUDA graph replay during general warmup to avoid replaying
        # graphs with stale KV cache block offsets from capture time.
        with self._graphs.no_cuda_graph():
            self._general_warmup_impl(resource_manager, warmup_requests_configs, ran)

    def _general_warmup_impl(
        self,
        resource_manager: ResourceManager,
        warmup_requests_configs: list[tuple[int, int]],
        ran: set[tuple[int, int]] | None = None,
    ) -> None:
        for num_tokens, num_gen_tokens in warmup_requests_configs:
            # General warmup builds no Helix context dummies; aggregated Helix
            # warms prefill in the autotuner warmup instead.
            if self.mapping.has_cp_helix() and num_tokens != num_gen_tokens:
                continue
            try:
                with self._dummy_requests.release_batch_context(
                    self._dummy_requests.create_warmup_request(
                        resource_manager, num_tokens, num_gen_tokens
                    ),
                    resource_manager,
                ) as batch:
                    if not self._agreement.should_run_warmup_batch(
                        batch,
                        num_tokens,
                        f"general, num_tokens={num_tokens}, num_gen_tokens={num_gen_tokens}",
                    ):
                        continue
                    logger.info(
                        f"Run warmup with {num_tokens} tokens, include {num_gen_tokens} generation tokens"
                    )
                    with self._warmup_timer.phase(
                        f"general shape num_tokens={num_tokens}, num_gen_tokens={num_gen_tokens}",
                        record=False,
                        log_start=False,
                    ):
                        with discard_nccl_window_tensor_outputs(
                            (getattr(self, "_warmup_inputs", None), batch)
                        ):
                            self._forward_warmup(
                                batch,
                                resource_manager,
                                enable_spec_decode=self._config.is_spec_decode,
                                runtime_draft_len=get_static_draft_len(self._config.spec_config),
                            )
                        torch.cuda.synchronize()
                    if ran is not None:
                        ran.add((num_tokens, num_gen_tokens))
            except torch.OutOfMemoryError:
                if self._agreement.is_distributed_forward():
                    # Peers are inside the same forward's collectives and
                    # cannot follow a rank-local skip.
                    raise
                if self.guided_decoder is not None:
                    # Input preparation enqueues the batch before model forward.
                    # An OOM may leave it unconsumed, or leave callbacks pending.
                    self.guided_decoder.reset_warmup_state()
                logger.warning(
                    f"OOM during general warmup with {num_tokens} tokens, "
                    f"{num_gen_tokens} generation tokens. Skipping."
                )
                # If the OOM aborted the forward between dispatch() and
                # combine(), the MoE A2A state machines are stuck in
                # ``dispatched`` and the next warmup will hit
                # ``dispatch called twice``. Reset them before retrying a
                # smaller shape.
                self._reset_moe_alltoall_state()
                torch.cuda.empty_cache()

    def _reset_moe_alltoall_state(self) -> None:
        """Reset all MoE all-to-all state machines reachable from ``self.model``.

        Each MoE backend keeps a small dispatch/combine phase state per layer
        (``MoeAlltoAll`` or ``NVLinkOneSided``). A forward that calls
        ``dispatch`` but raises before reaching ``combine`` (e.g., a warmup
        OOM mid-MoE) leaves that state in ``dispatched``, which fails the
        invariant on the next ``dispatch`` call. This helper walks the model
        and resets any A2A state found, so subsequent forwards start clean.
        """
        for module in self.model.modules():
            for attr_name in ("moe_a2a", "comm"):
                obj = getattr(module, attr_name, None)
                reset = getattr(obj, "reset_state", None)
                if callable(reset):
                    try:
                        reset()
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            f"Failed to reset MoE A2A state on {type(module).__name__}.{attr_name}: {e}"
                        )

    def _run_attention_warmup(
        self,
        resource_manager: ResourceManager,
        can_run_general_warmup: bool = True,
        can_run_context_warmup: bool | None = None,
    ) -> None:
        """Compile the attention kernels each enabled batch shape takes on its first forward.

        A capturable guided decoder rules out the generation and mixed shapes only; the context shape
        follows ``can_run_context_warmup`` (default: ``can_run_general_warmup``).
        """
        if not issubclass(self._config.attention_backend.Metadata, TrtllmAttentionMetadata):
            return
        if can_run_context_warmup is None:
            can_run_context_warmup = can_run_general_warmup

        logger.info("Running TRTLLM-Gen FMHA JIT warmup")

        warmup_requests_configs = []
        # A context-only cache cannot hold generation rows. The property is the same on every
        # rank of a role, so its shapes are left out here rather than skipped by agreement.
        supports_generation = not is_context_only_kv_cache(
            resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
        )
        if self.guided_decoder is None and supports_generation:
            # doesn't support guided decoding or a context-only cache
            warmup_requests_configs.append(
                (1 + self._config.max_total_draft_tokens, 1)
            )  # one generation request
        else:
            logger.debug("Skipped TRTLLM-Gen FMHA JIT warmup for Gen kernels")

        if can_run_context_warmup:
            warmup_requests_configs.append((1, 0))  # one context token
        else:
            logger.debug("Skipped TRTLLM-Gen FMHA JIT warmup for Ctx kernels")

        # A cache that keeps recurrent state (Kimi K3, Kimi Linear) has neither
        # warmup flag set unless the model lists context warmup shapes
        # (``warmup_context_tokens``). Otherwise only the generation shape above
        # runs here, the context and mixed configs are skipped, and
        # ``_run_mamba_hybrid_warmup`` compiles the prefill kernels.

        if self.guided_decoder is None and supports_generation and can_run_general_warmup:
            # The cute_dsl_mla FMHA lib now only support the generation-only batch, we need to
            # warmup the TRTLLM-Gen FMHA lib for the mixed context+generation batch.
            # One MIXED context+generation batch (1 ctx token + 1 gen request).
            warmup_requests_configs.append((1 + self._config.max_total_draft_tokens + 1, 1))
        else:
            logger.debug(
                "Skipped TRTLLM-Gen flashinfer_trtllm_gen FMHA lib JIT warmup When enable cute_dsl_mla FMHA lib"
            )

        for num_tokens, num_gen_requests in warmup_requests_configs:
            warmup_request = self._dummy_requests.create_warmup_request(
                resource_manager, num_tokens=num_tokens, num_gen_requests=num_gen_requests
            )

            with (
                self._graphs.no_cuda_graph(),
                self._dummy_requests.release_batch_context(
                    warmup_request, resource_manager
                ) as batch,
            ):
                if not self._agreement.should_run_warmup_batch(
                    batch,
                    num_tokens,
                    f"attention, num_tokens={num_tokens}, num_gen_requests={num_gen_requests}",
                ):
                    continue
                # The first forward of the process lands here, so this shape
                # also absorbs every first-touch JIT (CuTe DSL GEMM, FMHA
                # NVRTC grid, ...). Time it per shape so a slow startup can be
                # attributed without a debugger.
                with self._warmup_timer.phase(
                    f"attention shape num_tokens={num_tokens}, num_gen_requests={num_gen_requests}",
                    record=False,
                    log_start=True,
                ):
                    with discard_nccl_window_tensor_outputs(getattr(self, "_warmup_inputs", None)):
                        self._forward_warmup(
                            batch,
                            resource_manager,
                            enable_spec_decode=self._config.is_spec_decode,
                            runtime_draft_len=get_static_draft_len(self._config.spec_config),
                            trtllm_gen_jit_warmup=True,
                        )
                    torch.cuda.synchronize()

    @staticmethod
    def _release_megamoe_profiling_scratch() -> None:
        # MegaMoE tuning resources are shared across layers, so only the engine
        # can release them after its full autotune warmup and before graph
        # capture. Later eviction could invalidate a captured workspace pointer.
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as _megamoe_op

        release_megamoe_scratch = getattr(_megamoe_op, "release_megamoe_profiling_scratch", None)
        if release_megamoe_scratch is not None:
            release_megamoe_scratch()

    def _run_autotuner_warmup(
        self,
        resource_manager: ResourceManager,
        mode: AutotunerWarmupMode = AutotunerWarmupMode.CONTEXT_AND_SINGLE_GENERATION,
    ) -> None:
        """Runs forward passes to populate the autotuner cache.

        ``mode`` selects the batches to tune on; see ``AutotunerWarmupMode``.
        """
        from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8GemmRunner
        from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_autotune

        enable_megamoe_autotune = os.environ.get("MEGAMOE_TACTIC_AUTOTUNE", "0") == "1"
        enable_trtllm_autotuner = self._config.enable_autotuner
        # The runner whose breakable prefill graph captures the MegaMoE launch, if MegaMoE tunes.
        parent_runner = None
        if enable_megamoe_autotune:
            runner = self._graphs.breakable_cuda_graph_runner
            if runner is not None and runner.uses_parent_moe_graph:
                parent_runner = runner
        if not enable_trtllm_autotuner:
            if parent_runner is not None:
                from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
                    MEGAMOE_ALLOW_UNTUNED_PARENT_GRAPH_ATTR,
                )

                self.model.extra_attrs[MEGAMOE_ALLOW_UNTUNED_PARENT_GRAPH_ATTR] = True
            return

        graph_runner = None if mode is AutotunerWarmupMode.GENERATION_ONLY else parent_runner

        mxfp8_methods, native_mxfp8_methods, flashinfer_mxfp8_methods = _select_mxfp8_methods(self)

        # Every TP and PP rank must make the same backend decision before any
        # rank returns or enters a tuning forward with model collectives.
        if self.mapping.tp_size > 1 or self.mapping.has_pp():
            local_flashinfer_enabled = int(bool(flashinfer_mxfp8_methods))
            all_flashinfer_enabled = [local_flashinfer_enabled]
            if self.mapping.tp_size > 1:
                all_flashinfer_enabled = list(self.dist.tp_allgather(local_flashinfer_enabled))
            if self.mapping.has_pp():
                all_flashinfer_enabled = [
                    enabled
                    for stage_flags in self.dist.pp_allgather(all_flashinfer_enabled)
                    for enabled in stage_flags
                ]
            if any(all_flashinfer_enabled) and not all(all_flashinfer_enabled):
                forced_flashinfer = any(method.backend == "flashinfer" for method in mxfp8_methods)
                for method in mxfp8_methods:
                    method.disable_flashinfer_auto()
                flashinfer_mxfp8_methods = []
                if forced_flashinfer:
                    raise RuntimeError(
                        "FlashInfer MXFP8 was explicitly requested but is not "
                        "available on every TP/PP rank"
                    )
                logger.warning(
                    "FlashInfer MXFP8 availability differs across TP/PP ranks; "
                    "using the native TensorRT-LLM GEMM backend on every rank."
                )

        enable_flashinfer_mxfp8_autotuner = bool(flashinfer_mxfp8_methods)
        enable_native_mxfp8_autotuner = bool(native_mxfp8_methods)

        warmup_configs, curr_max_num_tokens = _autotuner_warmup_configs(
            self, resource_manager, mode
        )

        # The warmup runs again after the KV cache is rebuilt; when the token
        # shape is unchanged and no MXFP8 tuning is pending, the profiling
        # cache already holds every tactic this pass would tune. The token
        # shape comes from this rank's free KV capacity, so the whole forward
        # group must agree before any rank skips the collective-bearing pass.
        skip_completed_warmup = self._agreement.agree_flag(
            self._completed_autotuner_warmup_num_tokens == curr_max_num_tokens
            and not enable_flashinfer_mxfp8_autotuner
            and not enable_native_mxfp8_autotuner
        )
        if skip_completed_warmup:
            logger.info(
                "Skipping duplicate autotuner warmup for already completed "
                f"num_tokens={curr_max_num_tokens}"
            )
            # Release what earlier warmup phases cached, as the full pass does
            # below, so it does not inflate the memory baseline.
            clear_memory_buffers()
            torch.cuda.empty_cache()
            return

        AutoTuner.get().setup_distributed_state(self.mapping, self.dist)
        logger.info(
            f"Running autotuner warmup (TRT-LLM={enable_trtllm_autotuner}, "
            f"native MXFP8={enable_native_mxfp8_autotuner}, "
            f"FlashInfer MXFP8={enable_flashinfer_mxfp8_autotuner})..."
        )

        parent_moe_warmup_complete = graph_runner is None

        def run_autotuner_pass(autotune_context: Any, synchronize_trtllm_cache: bool) -> bool:
            """Run one isolated tuning pass with fresh synthetic batches."""
            nonlocal parent_moe_warmup_complete
            ran_forward = False
            configs = [(tokens, requests, False) for tokens, requests in warmup_configs]
            if synchronize_trtllm_cache and graph_runner is not None:
                (capture_tokens,) = self._config.prefill_cuda_graph_num_tokens
                configs.append((capture_tokens, 0, True))
            with self._graphs.no_cuda_graph(), autotune_context, contextlib.ExitStack() as scopes:
                if synchronize_trtllm_cache and enable_megamoe_autotune:
                    from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
                        MEGAMOE_TUNING_OP_PREFIX,
                    )
                    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
                        tune_megamoe_adaptive_buckets,
                    )

                    # A partial cache would make only the ranks with misses
                    # run the collective-bearing routed expert profiling.
                    AutoTuner.get().post_tune_merge_tactics(
                        custom_op_prefix=MEGAMOE_TUNING_OP_PREFIX
                    )
                    scopes.enter_context(tune_megamoe_adaptive_buckets())
                for num_tokens, batch_gen_requests, parent_moe_graph in configs:
                    warmup_request = self._dummy_requests.create_warmup_request(
                        resource_manager, num_tokens, batch_gen_requests
                    )
                    with self._dummy_requests.release_batch_context(
                        warmup_request, resource_manager
                    ) as batch:
                        if not self._agreement.should_run_warmup_batch(
                            batch,
                            num_tokens,
                            f"autotuner, num_tokens={num_tokens}, "
                            f"num_gen_requests={batch_gen_requests}",
                        ):
                            continue
                        with self._warmup_timer.phase(
                            f"autotuner shape num_tokens={num_tokens}, "
                            f"num_gen_requests={batch_gen_requests}",
                            record=False,
                            log_start=True,
                        ):
                            forward = partial(
                                self._forward_warmup,
                                batch,
                                resource_manager,
                                enable_spec_decode=self._config.is_spec_decode,
                                runtime_draft_len=get_static_draft_len(self._config.spec_config),
                            )
                            scope_inputs = (getattr(self, "_warmup_inputs", None), batch)
                            if parent_moe_graph:
                                assert graph_runner is not None
                                with enable_parent_moe_graph():
                                    graph_runner.warmup(forward, scope_inputs, steps=1)
                                parent_moe_warmup_complete = True
                            else:
                                with discard_nccl_window_tensor_outputs(scope_inputs):
                                    forward()
                            ran_forward = True
                            if synchronize_trtllm_cache:
                                # pp_recv in AutoTuner choose_one will never be called if there
                                # is no tuning op during the forward pass.
                                # So we need to make an extra call to consume the previous rank's
                                # pp_send to guarantee that the previous rank's pp_send is released.
                                AutoTuner.get().cache_pp_recv()
                                # Send the cache to the next PP rank before waiting for this
                                # forward's GPU work: that work ends with the activation send to
                                # the next rank, which may run a tuning op (such as the all-reduce
                                # of a tied embedding) before its activation receive, and that op
                                # waits for this cache.
                                AutoTuner.get().cache_pp_send()
                                # Clean the pp flag to avoid deadlock with synchronous send/recv
                                AutoTuner.get().clean_pp_flag()
                            torch.cuda.synchronize()
            return ran_forward

        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH", None)
        ran_native_forward = run_autotuner_pass(
            autotune(cache_path=cache_path), synchronize_trtllm_cache=True
        )
        ran_flashinfer_forward = False
        if enable_flashinfer_mxfp8_autotuner:
            ran_flashinfer_forward = run_autotuner_pass(
                flashinfer_mxfp8_autotune(), synchronize_trtllm_cache=False
            )
        # The model's declared hooks (the all-off default when it declares none): the warmup passes also run on
        # engines built without the runner's constructor.
        if runtime_hooks_of(self.model).merge_tuned_tactics_across_ranks:
            # Rank-local profiling noise must not leave tensor-parallel peers
            # serving different tactics for one shape: keep the fastest everywhere.
            # Collective; before the native MXFP8 cache below registers the tactics.
            AutoTuner.get().post_tune_merge_tactics()

        if enable_flashinfer_mxfp8_autotuner:
            if ran_flashinfer_forward:
                for method in flashinfer_mxfp8_methods:
                    method.mark_flashinfer_autotuned()
            else:
                forced_flashinfer = any(
                    method.backend == "flashinfer" for method in flashinfer_mxfp8_methods
                )
                for method in flashinfer_mxfp8_methods:
                    method.disable_flashinfer_auto()
                if forced_flashinfer:
                    raise RuntimeError(
                        "FlashInfer MXFP8 was explicitly requested but its autotuner "
                        "warmup forward could not run"
                    )
                logger.warning(
                    "FlashInfer MXFP8 autotuning could not run; using the native "
                    "TensorRT-LLM GEMM backend."
                )

        if enable_native_mxfp8_autotuner:
            if ran_native_forward:
                MXFP8GemmRunner.sync_all_tactic_caches(AutoTuner.get())
                for method in native_mxfp8_methods:
                    method.mark_native_autotuned()
            else:
                for method in native_mxfp8_methods:
                    method.disable_native_autotune()
                logger.warning(
                    "Native MXFP8 autotuning had no runnable warmup batch; "
                    "using the default native GEMM tactic."
                )

        if (
            cache_path
            and ran_flashinfer_forward
            and any(method.tune_mxfp8_backends for method in flashinfer_mxfp8_methods)
        ):
            AutoTuner.get().profiling_cache.save_cache(cache_path, self.mapping.rank)

        logger.info(
            f"[Autotuner] Cache size after warmup is {len(AutoTuner.get().profiling_cache)}"
        )
        AutoTuner.get().print_profiling_cache()

        self._release_megamoe_profiling_scratch()

        # Clear workspace buffers allocated during the autotuner forward pass.
        # The autotuner runs a context-only forward with max_num_tokens, which
        # causes the global Buffers pool to cache large MoE/GEMM workspaces.
        # If not cleared, these inflate the memory baseline seen by the KV cache
        # profiler, reducing memory available for activations during inference.
        clear_memory_buffers()
        torch.cuda.empty_cache()
        if ran_native_forward and parent_moe_warmup_complete:
            self._completed_autotuner_warmup_num_tokens = curr_max_num_tokens

    def _run_mamba_hybrid_warmup(self, resource_manager: ResourceManager) -> None:
        """Pre-JIT the Mamba SSD multi-seq + HAS_INITSTATES=True Triton kernels.

        Mamba hybrid models (e.g. Nemotron 3 Super 120B, Nemotron-Nano-12B-v2)
        skip ``_general_warmup`` because ``can_run_general_warmup`` is False
        when the KV cache manager keeps recurrent state. The default
        ``_run_autotuner_warmup`` then issues a single ``least_requests=True``
        prefill = 1 sequence with ``num_cached_tokens_per_seq = 0``, which only
        compiles the ``num_seqs == 1`` / ``HAS_INITSTATES=False`` variants of
        the SSD kernels. The first real serve iteration with chunked prefill
        and multiple context requests then triggers autotune of the missing
        variants mid-inference, producing a ~30 s stall / large P99 spike.

        This method runs two extra forward passes to compile those variants
        during warmup:

        1. ``least_requests=False``, chunk-ragged — splits
           ``curr_max_num_tokens`` into many short sequences, forcing the
           multi-seq path of
           ``cu_seqlens_to_chunk_indices_offsets_triton`` and its
           ``_cu_seqlens_triton_kernel``.
        2. ``least_requests=False`` inside
           ``Mamba2Metadata.force_initial_states_for_warmup()`` — same as (1)
           plus the ``HAS_INITSTATES=True`` variants of
           ``_state_passing_fwd_kernel``, ``_chunk_scan_fwd_kernel``, and
           ``_chunk_state_varlen_kernel``.

        Additionally, covers the remaining Triton int-specialization families of the GDN
        prefill elementwise kernels (``fuse_elementwise_ops.py``): Triton
        specializes int args (packed prefill token count and the strides equal
        to it) into ``==1`` / ``%16==0`` / other families, and
        ``_fused_gdn_post_conv`` forks on the ``HAS_DECODE`` constexpr. The
        two base shapes only ever compile the (``%16==0``,
        ``HAS_DECODE=False``) family, so the first mixed ctx+gen batch or
        non-16-aligned context length otherwise JIT-compiles mid-serving
        (~0.2-1.5 s, lock-stepped across ranks under SPMD).

        Runs regardless of ``enable_autotuner``. Wraps in ``autotune()`` when
        the autotuner is enabled so op-level (M,N,K) caches also get primed
        for these shapes. Set ``TLLM_MAMBA_MULTISEQ_WARMUP=0`` to disable.
        """
        if os.environ.get("TLLM_MAMBA_MULTISEQ_WARMUP", "1") != "1":
            return
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        if kv_cache_manager is None or not kv_cache_manager.keeps_recurrent_state:
            return

        token_num_upper_bound = min(
            self._config.max_num_tokens,
            self._config.max_batch_size * (self._config.max_seq_len - 1),
        )
        curr_max_num_tokens = kv_cache_manager.get_num_available_tokens(
            token_num_upper_bound=token_num_upper_bound,
            max_num_draft_tokens=self._config.original_max_draft_len,
        )
        # Rank-local capacity, so peers can disagree. Leaving the phase alone
        # would unbalance the per-shape agreement inside it.
        if not self._agreement.agree_flag(curr_max_num_tokens >= 4):
            return

        # Cap the multi-seq warmup token count so we don't fill the KV cache
        # to the brim. The autotuner warmup that ran just before this uses
        # ``least_requests=True`` (few long sequences) which fits comfortably
        # even when ``curr_max_num_tokens`` is close to the block ceiling.
        # ``least_requests=False`` instead spreads the token budget across
        # ``batch_size`` short sequences; when each sequence's length lands
        # exactly on a block boundary AND the KV cache has
        # ``num_extra_kv_tokens`` > 0 (e.g. spec decoding cases),
        # ``add_token`` needs to allocate one extra block per sequence, which
        # ``_create_warmup_request``'s ``blocks_to_use`` estimate doesn't
        # account for. On a small KV pool (e.g. Qwen3.5 hybrid with DFlash spec
        # decoding on a single H100: 259 blocks total, ``max_num_tokens=8192``
        # nearly saturates it), that extra per-sequence block overflows the
        # pool and crashes with "Can't allocate new blocks for window size N".
        # The point of this warmup is only to trigger ``num_seqs > 1`` +
        # ``HAS_INITSTATES=True`` kernel variants — a modest token budget
        # achieves that with plenty of block headroom.
        WARMUP_TOKEN_CAP = 4096
        capped_num_tokens = min(curr_max_num_tokens, WARMUP_TOKEN_CAP)

        logger.info("Running Mamba hybrid warmup (multi-seq + HAS_INITSTATES=True)...")

        # A model whose prefill kernel specializes on chunk alignment declares
        # it on its Mamba metadata class; the two passes then cover both
        # variants, for free since alignment is independent of HAS_INITSTATES.
        # Resolved the same way the runtime does, so warmup can't prime the
        # alignment variant of a class the runtime never instantiates.
        metadata_cls = resolve_mamba_metadata_cls(self.model, kv_cache_manager)
        chunk_alignment = metadata_cls.prefill_chunk_alignment

        # (num_tokens, num_gen_requests, least_requests, force_initstates,
        #  chunk_aligned)
        mamba_warmup_shapes = [
            (capped_num_tokens, 0, False, False, False),
            (capped_num_tokens, 0, False, True, True),
        ]

        # Extra shapes covering the remaining GDN prefill Triton
        # specialization families (see docstring). Context-token counts assume
        # capped_num_tokens % 16 == 0 (WARMUP_TOKEN_CAP is 16-aligned; only a
        # near-exhausted KV pool breaks this, degrading a missed family to
        # lazy compilation, i.e. the pre-fix behavior). The mixed ctx+gen
        # entries derive their context token count as
        # num_tokens - num_gen_requests * (1 + max_total_draft_tokens); with
        # speculative decoding the "%16!=0" entry may land on an aligned
        # count for some draft lengths -- acceptable, since the spec-dec
        # target-verify kernel variants are not covered here anyway. None of
        # these needs the chunk-aligned variant (the two base shapes cover
        # both alignments).
        # Rank-local capacity, so the gate is agreed like the phase entry above.
        # Only models with GDN layers run those kernels; the odd token counts
        # would otherwise add forward passes (and padding variants of the
        # breakable prefill graph) that no other hybrid model needs.
        has_gdn = any(isinstance(m, Qwen3NextGatedDeltaNet) for m in self.model.modules())
        if self._agreement.agree_flag(capped_num_tokens >= 32 and has_gdn):
            mamba_warmup_shapes += [
                # Prefill %16!=0 family, HAS_DECODE=False.
                (capped_num_tokens - 4, 0, False, False, False),
                # Mixed ctx+gen (HAS_DECODE=True), ctx tokens %16==0.
                (capped_num_tokens, 16, False, False, False),
                # Mixed ctx+gen (HAS_DECODE=True), ctx tokens %16!=0.
                (capped_num_tokens - 4, 2, False, False, False),
                # ==1 specialization (1-token context chunk remainder).
                (1, 0, False, False, False),
            ]
            # The two mixed entries above sample only the (%16==0, %16==0)
            # and (other, other) diagonal of the Triton specialization key
            # class(ctx_tokens) x class(gen_tokens), class in {==1, %16==0,
            # other} -- the first serving batch of each remaining combination
            # JIT-compiles mid-serving (~230 ms, in rank lockstep). Cover the
            # cross-terms, plus the 1-token context chunk remainder alongside
            # gens (reachable with chunked prefill). Gen token count is
            # num_gen_requests * t; with speculative decoding some classes
            # shift or become unreachable -- acceptable, as above.
            t = 1 + self._config.max_total_draft_tokens
            gen_odd = 2 if (2 * t) % 16 else 3
            cross_term_shapes = [
                # ctx %16==0, single gen token (==1 specialization).
                (capped_num_tokens - 16 + t, 1, False, False, False),
                # ctx %16!=0, single gen token.
                (capped_num_tokens - 5 + t, 1, False, False, False),
                # ctx %16==0, gen tokens %16!=0.
                (capped_num_tokens - 16 + gen_odd * t, gen_odd, False, False, False),
                # ctx %16!=0, gen tokens %16==0.
                (capped_num_tokens - 21 + 16 * t, 16, False, False, False),
                # ctx==1 chunk remainder x each gen-token class.
                (1 + t, 1, False, False, False),
                (1 + gen_odd * t, gen_odd, False, False, False),
                (1 + 16 * t, 16, False, False, False),
            ]
            # With speculative decoding a cross-term can exceed the token
            # budget; skip it on every rank or on none.
            mamba_warmup_shapes += [
                shape
                for shape in cross_term_shapes
                if self._agreement.agree_flag(shape[0] <= capped_num_tokens)
            ]

        autotuner_enabled = self._config.enable_autotuner
        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH", None)
        autotune_ctx = (
            autotune(cache_path=cache_path) if autotuner_enabled else contextlib.nullcontext()
        )

        with self._graphs.no_cuda_graph(), autotune_ctx:
            for (
                num_tokens_i,
                num_gen_requests_i,
                least_req_i,
                force_init_i,
                chunk_aligned_i,
            ) in mamba_warmup_shapes:
                init_ctx = (
                    Mamba2Metadata.force_initial_states_for_warmup()
                    if force_init_i
                    else contextlib.nullcontext()
                )
                shape = (
                    f"Mamba hybrid, num_tokens={num_tokens_i}, "
                    f"num_gen_requests={num_gen_requests_i}, "
                    f"force_initstates={force_init_i}"
                )
                with init_ctx:
                    try:
                        warmup_request = self._dummy_requests.create_warmup_request(
                            resource_manager,
                            num_tokens_i,
                            num_gen_requests_i,
                            least_requests=least_req_i,
                            chunk_alignment=chunk_alignment,
                            chunk_aligned=chunk_aligned_i,
                        )
                    except torch.OutOfMemoryError as e:
                        if self._agreement.is_distributed_forward():
                            raise
                        logger.warning(
                            f"Warmup skipped for shape ({shape}): {type(e).__name__}: {e}"
                        )
                        torch.cuda.empty_cache()
                        continue
                    except RuntimeError as e:
                        # The known KV allocation failure happens before
                        # forward and is recoverable only when no peer worker
                        # can advance independently. Any other RuntimeError is
                        # a defect, not a capacity limit, and is fatal.
                        if self._agreement.is_distributed_forward():
                            raise
                        if "Can't allocate new blocks for window size" not in str(e):
                            raise
                        logger.warning(
                            f"Warmup skipped for shape ({shape}): {type(e).__name__}: {e}"
                        )
                        torch.cuda.empty_cache()
                        continue

                    try:
                        with self._dummy_requests.release_batch_context(
                            warmup_request, resource_manager
                        ) as batch:
                            if not self._agreement.should_run_warmup_batch(
                                batch, num_tokens_i, shape
                            ):
                                continue
                            with discard_nccl_window_tensor_outputs(
                                (getattr(self, "_warmup_inputs", None), batch)
                            ):
                                self._forward_warmup(
                                    batch,
                                    resource_manager,
                                    enable_spec_decode=self._config.is_spec_decode,
                                    runtime_draft_len=get_static_draft_len(
                                        self._config.spec_config
                                    ),
                                )

                            if autotuner_enabled:
                                AutoTuner.get().cache_pp_recv()
                                AutoTuner.get().cache_pp_send()
                                AutoTuner.get().clean_pp_flag()

                            torch.cuda.synchronize()
                    # Once peers can enter warmup synchronization or forward,
                    # any rank-local exception can strand them in a collective.
                    except Exception as e:  # noqa: BLE001
                        if self._agreement.is_distributed_forward():
                            raise
                        # ``torch.OutOfMemoryError`` is a ``RuntimeError``
                        # subclass; anything outside that hierarchy is a defect
                        # rather than a capacity limit.
                        if not isinstance(e, RuntimeError):
                            raise
                        # A single-rank warmup is a pure perf optimization. If
                        # a forward shape does not fit, it can be compiled
                        # lazily on the first real request.
                        logger.warning(
                            f"Warmup skipped for shape ({shape}): {type(e).__name__}: {e}"
                        )
                        # An OOM between dispatch() and combine() leaves the
                        # local MoE A2A state in ``dispatched``.
                        self._reset_moe_alltoall_state()
                        torch.cuda.empty_cache()

        clear_memory_buffers()
        torch.cuda.empty_cache()

    def _prewarm_engram_kernels(
        self, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
    ) -> None:
        """Compile Engram kernels before conditional model warmup."""
        from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
            CSA2CacheManager,
        )

        if not isinstance(kv_cache_manager, CSA2CacheManager):
            return

        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Engram

        with torch.inference_mode():
            for module in self.model.modules():
                if isinstance(module, DeepseekV41Engram):
                    module.warmup_kernels()
        torch.cuda.synchronize()
        # Idle attention-DP ranks also finish JIT before collective forwards.
        if self.mapping.tp_size > 1 and self.dist is not None:
            self.dist.tp_allgather(1)
        logger.info("Engram kernel prewarm complete")

    def _prewarm_csa2_sparse_indexer(
        self, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
    ) -> None:
        """Compile the DeepGEMM sparse MQA-logits kernels of the CSA2 candidate
        consumers before the first collective-bearing forward.

        Like `_warmup_dg_paged_mqa_logits_metadata` for DSA, this moves
        deep_gemm's JIT (nvcc/ptxas, several seconds per kernel) out of the
        warm-up forwards, where it would count against the MoE all-to-all
        completion deadline. The kernels are specialized on the candidate
        geometry only, so one compile per kernel covers every layer and batch.
        Best-effort: a failure here only defers the compile to the first use.
        """
        from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
            CSA2CacheManager,
        )

        if not isinstance(kv_cache_manager, CSA2CacheManager):
            return

        from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import (
            CSA2Indexer,
            prewarm_prefill_topk,
            prewarm_sparse_candidate_kernels,
        )
        from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode, CSA2Params

        config = self.model.model_config.pretrained_config
        layout = kv_cache_manager.layout
        with torch.inference_mode():
            try:
                compiled = prewarm_sparse_candidate_kernels(
                    layout,
                    config.index_n_heads,
                    config.index_head_dim,
                    torch.device("cuda"),
                )
            except RuntimeError as e:
                logger.warning(f"CSA2 sparse indexer prewarm skipped. {type(e).__name__}: {e}")
                compiled = False
            # The backends build their indexers at their first forward: build the same Top-K
            # configuration to compile every prefill engine a context pass can request.
            options = next(
                (
                    module.backend.sparse_params
                    for module in self.model.modules()
                    if isinstance(
                        getattr(getattr(module, "backend", None), "sparse_params", None),
                        CSA2Params,
                    )
                ),
                None,
            )
            try:
                widths = prewarm_prefill_topk(
                    CSA2Indexer(
                        layout, index, config.index_n_heads, config.index_head_dim, options=options
                    ).top_k
                    for index in range(len(layout.compress_ratios))
                    if layout.layer(index).mode in (CSA2Mode.FULL, CSA2Mode.REINDEX)
                )
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                logger.warning(f"CSA2 prefill Top-K prewarm skipped. {type(e).__name__}: {e}")
                widths = []
            if widths:
                logger.info(f"CSA2 prefill Top-K prewarm compiled widths {widths}")
        torch.cuda.synchronize()
        if self.mapping.tp_size > 1 and self.dist is not None:
            self.dist.tp_allgather(1)
        if compiled:
            logger.info("CSA2 sparse indexer prewarm complete")

    def _prewarm_minimax_m3_msa_indexer(
        self, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
    ) -> None:
        """Load the MSA indexer's KV-split proxy variants, which no warmup forward plans,
        compiling those the rehearsal did not build (``_queue_minimax_m3_msa_indexer_builds``)."""
        args = _minimax_m3_msa_indexer_prewarm_args(self, kv_cache_manager)
        if args is None:
            return
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_indexer import (
            prewarm_split_proxy_variants,
        )

        with torch.inference_mode():
            prewarm_split_proxy_variants(*args)
        torch.cuda.synchronize()
        if self.mapping.tp_size > 1 and self.dist is not None:
            self.dist.tp_allgather(1)
        logger.info("MiniMax-M3 MSA indexer prewarm complete")


def _minimax_m3_msa_indexer_prewarm_args(
    warmup: DecoderWarmup, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
) -> tuple[torch.dtype, int, int] | None:
    """The arguments of the MSA indexer's split-proxy prewarm (``prewarm_split_proxy_variants``)
    on ``kv_cache_manager``, or None for a model without that indexer. A function of the warmup,
    not a method: tests run the warmup's methods on stand-in objects."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3KVCacheManagerV2,
    )

    if not isinstance(kv_cache_manager, MiniMaxM3KVCacheManagerV2):
        return None
    sparse_config = warmup.sparse_attention_config
    if (
        not isinstance(sparse_config, MiniMaxM3SparseAttentionConfig)
        or sparse_config.implementation != "msa"
    ):
        return None
    params = sparse_config.to_sparse_metadata_params(
        pretrained_config=warmup.model.model_config.pretrained_config
    )
    index_dtype = (
        torch.float8_e4m3fn if kv_cache_manager.indexer_kv_dtype == "fp8" else torch.bfloat16
    )
    return (
        index_dtype,
        params.sharded_index_head_count(warmup.mapping),
        kv_cache_manager.tokens_per_block,
    )


def _queue_minimax_m3_msa_indexer_builds(
    warmup: DecoderWarmup, kv_cache_manager: KVCacheManager | KVCacheManagerV2
) -> None:
    """In the rehearsal, queue the builds of the MSA indexer's KV-split proxy variants, which the
    warmup's prewarm (``DecoderWarmup._prewarm_minimax_m3_msa_indexer``) then loads. A function of
    the warmup, not a method: tests run the warmup's methods on stand-in objects."""
    args = _minimax_m3_msa_indexer_prewarm_args(warmup, kv_cache_manager)
    if args is None:
        return
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_indexer import (
        queue_split_proxy_variant_builds,
    )

    with torch.inference_mode():
        queue_split_proxy_variant_builds(*args)


def _rehearsal_configs(
    warmup: DecoderWarmup, warmup_configs: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The rehearsal's batches as ``(num_tokens, num_gen_requests)``: the autotuner warmup's
    ``warmup_configs`` and, where they have both a context and a generation batch, one mixed
    batch. Its one generation request and its context rows add up to the context batch's
    tokens, as far as one request fewer than the batch size holds them. A step with both kinds
    of rows can take paths that neither a pure prefill nor a pure decode takes, such as those
    of a model whose decode kernels run pure generation steps only. A function of the warmup,
    not a method: tests run the warmup's methods on stand-in objects."""
    context_tokens = [num_tokens for num_tokens, num_gen in warmup_configs if num_gen == 0]
    if not context_tokens or not any(num_gen for _, num_gen in warmup_configs):
        return warmup_configs
    config = warmup._config
    tokens_per_gen_request = 1 + config.max_total_draft_tokens
    num_ctx_tokens = min(
        max(context_tokens) - tokens_per_gen_request,
        (config.max_batch_size - 1) * (config.max_seq_len - 1),
    )
    if num_ctx_tokens < 1:
        return warmup_configs
    return [*warmup_configs, (num_ctx_tokens + tokens_per_gen_request, 1)]


def _autotuner_warmup_configs(
    warmup: DecoderWarmup, resource_manager: ResourceManager, mode: AutotunerWarmupMode
) -> tuple[list[tuple[int, int]], int]:
    """The autotuner warmup's batches for ``mode`` as ``(num_tokens, num_gen_requests)``, and
    its largest token count. A function of the warmup, not a method: tests run the warmup's
    methods on stand-in objects.

    A context batch of the most tokens this rank's KV cache holds, then generation requests:
    one with its draft tokens, or ``max_batch_size`` of them (``CONTEXT_AND_FULL_GENERATION``);
    with ``GENERATION_ONLY``, the generation batch alone.
    """
    kv_cache_manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    tokens_per_gen_request = 1 + warmup._config.max_total_draft_tokens
    num_gen_requests = min(
        warmup._config.max_batch_size,
        warmup._config.max_num_tokens // tokens_per_gen_request,
    )
    max_gen_batch_tokens = num_gen_requests * tokens_per_gen_request
    if mode is AutotunerWarmupMode.GENERATION_ONLY:
        return [(max_gen_batch_tokens, num_gen_requests)], max_gen_batch_tokens
    token_num_upper_bound = min(
        warmup._config.max_num_tokens,
        warmup._config.max_batch_size * (warmup._config.max_seq_len - 1),
    )
    curr_max_num_tokens = kv_cache_manager.get_num_available_tokens(
        token_num_upper_bound=token_num_upper_bound,
        max_num_draft_tokens=warmup._config.original_max_draft_len,
    )
    warmup_configs = [(curr_max_num_tokens, 0)]
    if (
        warmup.guided_decoder is None
        and not warmup.mapping.has_pp()
        and not is_context_only_kv_cache(kv_cache_manager)
    ):
        # Add generation requests to warmup the autotuner cache.
        if mode is AutotunerWarmupMode.CONTEXT_AND_FULL_GENERATION:
            warmup_configs.append((max_gen_batch_tokens, num_gen_requests))
        else:
            warmup_configs.append((tokens_per_gen_request, 1))
    return warmup_configs, curr_max_num_tokens


def _select_mxfp8_methods(warmup: DecoderWarmup) -> tuple[list, list, list]:
    """This rank's MXFP8 linear methods, and those the autotuner warmup tunes. A
    function of the warmup, not a method: tests run the warmup's methods on
    stand-in objects.

    Returns ``(all, native, flashinfer)``. It also sets each method's dispatch
    for the warmup and serving, the same way on every call; the warmup then
    agrees the FlashInfer choice across ranks.
    """
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    )
    from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod, mxfp8_gemm_backend_override

    mxfp8_methods = []
    for module in warmup.model.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, MXFP8LinearMethod):
            mxfp8_methods.append(quant_method)

    # This engine owns startup warmup, so it explicitly opts its MXFP8
    # methods into native tuning. Standalone modules and engine paths that
    # skip this warmup remain on the direct native op.
    for method in mxfp8_methods:
        method.enable_native_autotune()

    # Native and FlashInfer tuning are independent. Capture native
    # eligibility before enabling graph-only FlashInfer dispatch.
    native_mxfp8_methods = [method for method in mxfp8_methods if method.needs_native_autotune]
    compile_all_batches = (
        warmup._config.torch_compile_enabled and not warmup._config.torch_compile_prefill_only
    )
    if compile_all_batches and mxfp8_gemm_backend_override() is None:
        # Compiled auto dispatch uses native; do not tune unused backends.
        # Prefill-only compile retains the eager generation-graph policy.
        for method in mxfp8_methods:
            method.disable_flashinfer_auto()
    use_mxfp8_flashinfer_graph_default = (
        warmup._graphs.enabled
        and not compile_all_batches
        and mxfp8_gemm_backend_override() is None
        and any(
            getattr(module, "_use_flashinfer_mxfp8_decode_graph_default", False)
            for module in warmup.model.modules()
        )
    )
    if use_mxfp8_flashinfer_graph_default:
        for quant_method in mxfp8_methods:
            quant_method.enable_flashinfer_auto()
    # PP has no handoff for the per-operator cache in the FlashInfer pass.
    tune_mxfp8_backends = (
        not compile_all_batches
        and not warmup.mapping.has_pp()
        and IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE
    )
    for quant_method in mxfp8_methods:
        quant_method.tune_mxfp8_backends = tune_mxfp8_backends and quant_method.backend == "auto"
    # An explicit auto setting stays intact, but compiled auto dispatch
    # uses native GEMM. Do not run or mark an unused FlashInfer tuning pass.
    flashinfer_mxfp8_methods = [
        method
        for method in mxfp8_methods
        if method.needs_flashinfer_autotune
        and (not compile_all_batches or method.backend == "flashinfer")
    ]
    return mxfp8_methods, native_mxfp8_methods, flashinfer_mxfp8_methods


def _generation_only(warmup: DecoderWarmup) -> bool:
    """Whether the warmup runs pure-generation shapes only: Helix ranks on a disaggregated
    generation server and decode-only workers never run a context batch; aggregated Helix ranks
    prefill too. All follow from the configuration, so every rank agrees. A function of the
    warmup, not a method: tests run the warmup's methods on stand-in objects.
    """
    disagg_helix = warmup.mapping.has_cp_helix() and warmup._config.is_disagg
    return disagg_helix or is_decode_only(warmup.sparse_attention_config)


def _autotuner_warmup_mode(warmup: DecoderWarmup) -> AutotunerWarmupMode:
    """The batches the autotuner warmup tunes on (``AutotunerWarmupMode``), which the rehearsal
    runs too. A function of the warmup, not a method: tests run the warmup's methods on stand-in
    objects."""
    if _generation_only(warmup):
        return AutotunerWarmupMode.GENERATION_ONLY
    if warmup.mapping.has_cp_helix():
        return AutotunerWarmupMode.CONTEXT_AND_FULL_GENERATION
    return AutotunerWarmupMode.CONTEXT_AND_SINGLE_GENERATION
