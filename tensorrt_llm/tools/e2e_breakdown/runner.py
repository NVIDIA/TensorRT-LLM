# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the engine of a serving configuration on every rank and time the forwards of the cases.

Each rank builds its executor with ``create_py_executor``, as a serving worker does, from the
serving configuration with the settings of ``cases.engine_llm_args`` and no KV cache estimation,
but without the engine's startup warmup, which prepares every batch shape a server may run. The
tool warms up the cases' batches instead: each runs once eagerly, which compiles its kernels, while
the autotuner tunes the shapes the forward reaches; then the decode cases' CUDA graphs are captured
with only the forward's start and end probes, and their replays give each decode case's reference
time. Every case runs untimed forwards of its own before the timed ones. Prefill cases run
eagerly, once with a bracket recording and once with the probes. Then the decode graphs are
captured again with the probes, and their replays give the decode cases' breakdowns. The probes
time every decoder layer, and the modules of a few layers of each layer kind
(``cases.module_layers``). The ranks start every timed forward together after a barrier: a prefill
forward once their GPUs are idle, a decode graph's replay already queued on every rank behind a
hold of its GPU, which the ranks release together.

Every case starts from the same cache contents (seeded random bytes in every cache pool, then
seeded Gaussian DSA index keys, quantized as the indexer quantizes its keys) and feeds seeded
random token ids, so that data-dependent kernels (MoE routing, sparse attention selection) see
varied inputs, and the tool checks that each forward ran those ids. The ranks of a
tensor-parallel group run the same ids. Under attention DP every rank runs the case's batch as its
own, with ids of its own, so the experts see the tokens of all ranks as in serving. A DFlash2
drafter maps every dummy request to its dummy slot, whose history is zero: the drafter part of a
step is cheaper than in serving.

Under one-engine speculative decoding the random draft tokens match none of the target's, so the
decode cases need the acceptance of their steps pinned (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``,
as perf-sanity pins it): the tool refuses to run them without it, checks that every replayed step's
requests accepted a pinned count, and reports the tokens per step.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from cuda.bindings import driver

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.distributed.ops import warmup_named_allreduce_topologies
from tensorrt_llm._torch.memory_buffer_utils import clear_memory_buffers
from tensorrt_llm._torch.modeling_v2 import breakdown
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm._torch.pyexecutor.hang_detector import distributed_warmup_guard
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.utils import (
    get_draft_kv_cache_manager,
    get_static_draft_len,
    resolve_draft_len,
)
from tensorrt_llm._utils import global_mpi_rank, global_mpi_size, mpi_barrier, mpi_comm
from tensorrt_llm.executor.base_worker import _init_hf_modules
from tensorrt_llm.executor.utils import create_mpi_comm_session, get_spawn_proxy_process_env
from tensorrt_llm.llmapi._load_balance_env import LAUNCH_QUEUES_ENV, configure_moe_launch_queues
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs, update_llm_args_with_extra_dict
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.llmapi.mpi_session import MpiPoolSession, set_mpi_session_cpp
from tensorrt_llm.llmapi.utils import configure_cpu_affinity
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import cache_regions, fill_random_

from .cases import (
    DEFAULT_MODULE_LAYERS_PER_KIND,
    FORCE_ACCEPTED_TOKENS_ENV,
    BreakdownCase,
    check_pinned_acceptance,
    engine_llm_args,
    forced_acceptance,
    module_layers,
    pinned_tokens_per_step,
)

#: One iteration of a case: its segments in forward order.
Forward = List[breakdown.Segment]

#: CUDA caching-allocator counters that rise when it gives memory back to the driver or retries an
#: allocation after freeing its cache: synchronizing calls, which a timed forward must not make.
ALLOCATOR_RELEASE_STATS = ("num_alloc_retries", "num_device_free", "reserved_bytes.all.freed")


@dataclass(frozen=True)
class RankSpec:
    """What every rank of a breakdown runs; the MPI session sends it to the ranks."""

    model: str
    llm_args: TorchLlmArgs
    cases: Tuple[BreakdownCase, ...]
    iterations: int
    warmup: int
    seed: int
    log_level: str
    module_layers_per_kind: Optional[int]


def _set_log_level(level: str) -> None:
    # As in the serving workers, TLLM_LOG_LEVEL takes precedence.
    if os.environ.get(logger.ENV_VARIABLE) is None:
        logger.set_level(level)


def build_llm_args(
    model: str,
    config: Mapping[str, Any],
    cases: Sequence[BreakdownCase],
    *,
    load_format: str,
) -> TorchLlmArgs:
    """The engine's llm_args, from a serving configuration and the breakdown's settings.

    ``config`` is what ``trtllm-serve --config`` reads, for the checkpoint directory ``model``; the
    breakdown's settings are those of ``cases.engine_llm_args``.
    """

    def llm_args(overrides: Mapping[str, Any]) -> TorchLlmArgs:
        merged = update_llm_args_with_extra_dict(
            {"model": model, "backend": "pytorch"}, dict(overrides)
        )
        return TorchLlmArgs(**merged)

    serving = llm_args(config)
    spec_config = serving.speculative_config
    tokens_per_decode_step = 1 if spec_config is None else spec_config.tokens_per_gen_step
    one_engine = spec_config is not None and spec_config.spec_dec_mode.use_one_engine()
    # The ranks run with this process's environment and the configuration's overrides on top.
    check_pinned_acceptance(
        cases,
        one_engine_spec_decode=one_engine,
        forced=forced_acceptance({**os.environ, **(serving.env_overrides or {})}),
    )
    # One-engine speculative decoding captures a decode graph per sampling variant, unless the
    # graphs are planned before the variant is known (confidence scheduling).
    greedy_graphs_only = one_engine and not getattr(
        spec_config, "enable_confidence_scheduling", False
    )
    args = llm_args(
        engine_llm_args(
            config,
            cases,
            tokens_per_decode_step=tokens_per_decode_step,
            load_format=load_format,
            greedy_graphs_only=greedy_graphs_only,
        )
    )
    mapping = args.parallel_config.to_mapping()
    if mapping.pp_size > 1 or mapping.cp_size > 1:
        raise NotImplementedError(
            "the E2E breakdown runs one batch on every rank of a tensor- and expert-parallel "
            "engine, or one per rank under attention DP: pipeline and context parallelism are "
            "not supported"
        )
    # As the LLM API's model loader does for a local checkpoint before it starts the workers.
    ModelLoader(args)._update_from_hf_quant_config()
    return args


def run_breakdown(
    model: str,
    config: Mapping[str, Any],
    cases: Sequence[BreakdownCase],
    *,
    iterations: int = 10,
    warmup: int = 3,
    seed: int = 0,
    load_format: str = "dummy",
    log_level: str = "info",
    module_layers_per_kind: Optional[int] = DEFAULT_MODULE_LAYERS_PER_KIND,
) -> List[Dict[str, Any]]:
    """Measure ``cases`` on every rank of the engine ``config`` builds; one result per rank.

    The ranks are those of the launcher a serving LLM would use: the external MPI processes of
    ``trtllm-llmapi-launch``, or MPI workers spawned on this node; a single-rank engine runs in
    this process. ``log_level`` applies to this process and to rank 0; the other ranks keep theirs.
    The modules of ``module_layers_per_kind`` layers of each layer kind are probed, of every layer
    when None (``cases.module_layers``).
    """
    _set_log_level(log_level)
    llm_args = build_llm_args(model, config, cases, load_format=load_format)
    spec = RankSpec(
        model,
        llm_args,
        tuple(cases),
        iterations,
        warmup,
        seed,
        log_level,
        module_layers_per_kind,
    )
    world_size = llm_args.parallel_config.world_size
    if get_spawn_proxy_process_env():
        session = create_mpi_comm_session(world_size)
    elif world_size > 1:
        session = MpiPoolSession(n_workers=world_size)
    else:
        return [run_rank(spec)]
    try:
        results: Any = session.submit_sync(run_rank, spec)
    finally:
        session.shutdown()
    # The session of trtllm-llmapi-launch returns the exception of the first rank that failed in
    # place of the ranks' results.
    if isinstance(results, BaseException):
        raise results
    return results


def run_rank(spec: RankSpec) -> Dict[str, Any]:
    """This rank's part of a breakdown: build the engine, measure every case, shut the engine down.

    Every rank of the session runs it at once.
    """
    with _rank_environment(spec.llm_args, spec.log_level):
        runner = BreakdownRunner(
            spec.model,
            spec.llm_args,
            seed=spec.seed,
            module_layers_per_kind=spec.module_layers_per_kind,
        )
        try:
            cases = runner.measure(spec.cases, iterations=spec.iterations, warmup=spec.warmup)
            return {
                "rank": global_mpi_rank(),
                "tokens_per_decode_step": runner.tokens_per_decode_step,
                "forced_acceptance": runner.forced_acceptance,
                "layer_kinds": runner.layer_kinds(),
                "module_layers": (
                    None if runner.module_layers is None else sorted(runner.module_layers)
                ),
                "cases": cases,
            }
        finally:
            runner.shutdown()


@contextlib.contextmanager
def _rank_environment(llm_args: TorchLlmArgs, log_level: str) -> Iterator[None]:
    """What an executor worker sets up before it builds its engine, and no KV cache estimation.

    The setup is that of ``worker_main`` and ``BaseWorker._configure_device``. The process
    environment is restored afterwards.
    """
    saved = dict(os.environ)
    try:
        launch_queues = os.environ.get(LAUNCH_QUEUES_ENV)
        if llm_args.env_overrides:
            os.environ.update(llm_args.env_overrides)
        queue_overrides = configure_moe_launch_queues(
            getattr(llm_args, "moe_config", None),
            llm_args.env_overrides,
            initial_setting=launch_queues,
        )
        if queue_overrides is not llm_args.env_overrides:
            llm_args.env_overrides = queue_overrides
        os.environ["TRTLLM_SKIP_KV_CACHE_ESTIMATION"] = "1"
        if llm_args.trust_remote_code:
            _init_hf_modules()
        mpi_barrier()
        set_mpi_session_cpp(mpi_comm())
        rank = global_mpi_rank()
        if rank == 0:
            _set_log_level(log_level)
        if global_mpi_size() > 1:
            logger.set_rank(rank)
        device = rank % torch.cuda.device_count()
        torch.cuda.set_device(device)
        configure_cpu_affinity(device)
        yield
    finally:
        for name in set(os.environ) - set(saved):
            del os.environ[name]
        for name, value in saved.items():
            if os.environ.get(name) != value:
                os.environ[name] = value


@contextlib.contextmanager
def _without_startup_warmup() -> Iterator[List[ModelEngine]]:
    """Build executors whose engines skip their startup warmup; yields the engines that skipped it.

    The startup warmup prepares every batch shape a server may run; ``BreakdownRunner.warm_up``
    prepares the shapes of the cases.
    """
    skipped: List[ModelEngine] = []

    def skip(engine: ModelEngine, resource_manager: Any = None) -> None:
        skipped.append(engine)

    warmup = ModelEngine.warmup
    ModelEngine.warmup = skip
    try:
        yield skipped
    finally:
        ModelEngine.warmup = warmup


@contextlib.contextmanager
def _without_gc() -> Iterator[None]:
    """Python's cyclic garbage collector off, after one collection.

    A collection's pause in an eager forward leaves the GPU idle inside whichever segment is open.
    """
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _align_ranks() -> None:
    """Start the ranks' next eager forward together, once their GPUs are idle.

    A rank that starts a forward late times as the other ranks' wait in its first collective.
    """
    torch.cuda.synchronize()
    mpi_barrier()


#: How long a GPU stays held before it starts its queued work anyway (``_HeldStart``).
_HOLD_TIMEOUT_S = 10.0


def _check_cu(error: Any, call: str) -> None:
    if error != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{call} failed: {error!r}")


class _HeldStart:
    """Starts the GPUs of the ranks together on work that each rank queued while its GPU was held.

    ``hold`` makes the stream wait for a word in pinned, device-mapped host memory, so the work
    queued on it next waits too, and ``release`` writes the word. The ranks hold their GPUs, queue
    a decode graph's replay, meet at a barrier and release their GPUs: every GPU starts the replay
    within the barrier's exit skew, with the whole replay queued. A rank whose host launches its
    replay later therefore delays no collective of the replay.

    A call that waits for the held stream's work blocks until the GPU starts. ``timeout_s`` after
    ``hold`` the GPU starts anyway, and ``release`` reports the expiry.
    """

    def __init__(self, stream: torch.cuda.Stream, timeout_s: float = _HOLD_TIMEOUT_S) -> None:
        self._stream = int(stream.cuda_stream)
        self._timeout_s = timeout_s
        error, self._host = driver.cuMemHostAlloc(
            4, driver.CU_MEMHOSTALLOC_PORTABLE | driver.CU_MEMHOSTALLOC_DEVICEMAP
        )
        _check_cu(error, "cuMemHostAlloc")
        error, self._device = driver.cuMemHostGetDevicePointer(self._host, 0)
        _check_cu(error, "cuMemHostGetDevicePointer")
        self._word = ctypes.c_uint32.from_address(self._host)
        self._word.value = 0
        self._generation = 0
        self._timer: Optional[threading.Timer] = None
        self._expired = False

    def hold(self) -> None:
        """Hold the work queued on the stream next, once the device is idle, until ``release``."""
        torch.cuda.synchronize()
        self._generation = (self._generation + 1) & 0xFFFFFFFF
        (error,) = driver.cuStreamWaitValue32(
            self._stream,
            self._device,
            self._generation,
            driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
        )
        _check_cu(error, "cuStreamWaitValue32")
        self._expired = False
        self._timer = threading.Timer(self._timeout_s, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self) -> None:
        self._expired = True
        self._word.value = self._generation

    def release(self) -> bool:
        """Start the held work; False if ``timeout_s`` had started it already."""
        self._word.value = self._generation
        if self._timer is not None:
            self._timer.cancel()
            self._timer.join()
            self._timer = None
        return not self._expired

    def close(self) -> None:
        if self._host:
            (error,) = driver.cuMemFreeHost(self._host)
            self._host = 0
            _check_cu(error, "cuMemFreeHost")


#: fp32(1 / 448): E4M3's largest finite value is 448.
_INV_E4M3_MAX = torch.tensor(1.0 / 448.0, dtype=torch.float32).item()
#: Tokens of index keys generated at a time (``_IndexKeys.fill_``), bounding its temporaries.
_INDEX_KEY_FILL_TOKENS = 1 << 16


def _ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Positive fp32 ``x`` rounded up to a power of two."""
    bits = x.view(torch.int32)
    exponent = bits & 0x7F800000
    exponent = torch.where((bits & 0x007FFFFF) != 0, exponent + 0x00800000, exponent)
    return exponent.view(torch.float32)


class _IndexKeys:
    """The DSA indexer's FP8 key cache, filled with keys as the indexer's quantizer writes them.

    Each page of an index-key pool holds ``tokens_per_block`` tokens' E4M3 keys, then their FP32
    scales, one per ``quant_block_size`` elements; a layer's pages are every
    ``indexer_k_cache_page_scale``-th page of its pool. ``fill_`` draws every key element from
    N(0, 1) in BF16, the dtype of the keys the indexer quantizes, and quantizes each block as the
    indexer does: E4M3 codes with a UE8M0 scale, ``max(amax, 1e-12) / 448`` rounded up to a power
    of two. The indexer's logits and the cost of its top-k selection follow the keys'
    distribution: random bytes would make the FP32 scales span dozens of decades.
    """

    def __init__(self, kv_cache_manager: Any) -> None:
        pools = getattr(kv_cache_manager, "indexer_k_cache_pool_per_layer", None) or []
        if isinstance(pools, dict):
            pools = list(pools.values())
        # A layer that owns no index keys has no pool (None).
        pools = [pool for pool in pools if pool is not None]
        self.pages: List[torch.Tensor] = []
        self.tokens_per_block = self.head_dim = self.block = 0
        if not pools:
            return
        if getattr(kv_cache_manager, "use_fp4", False) or (
            getattr(kv_cache_manager, "indexer_k_dtype", "fp8") != "fp8"
        ):
            raise ValueError("the E2E breakdown fills FP8 DSA index keys only")
        self.tokens_per_block = int(kv_cache_manager.tokens_per_block)
        self.head_dim = int(kv_cache_manager.index_head_dim)
        self.block = int(kv_cache_manager.quant_block_size)
        if self.head_dim % self.block:
            raise ValueError(f"index head dim {self.head_dim} is not a multiple of {self.block}")
        page_bytes = self.tokens_per_block * (self.head_dim + self.head_dim // self.block * 4)
        page_scale = int(getattr(kv_cache_manager, "indexer_k_cache_page_scale", 1))
        for pool in pools:
            pages = pool.view(pool.shape[0], -1)
            if pages.dtype != torch.uint8 or pages.shape[1] != page_bytes:
                raise ValueError(
                    f"an index-key pool of {pages.dtype} pages of {pages.shape[1]} elements, not "
                    f"of {page_bytes} bytes ({self.tokens_per_block} tokens' {self.head_dim} FP8 "
                    "keys and their scales)"
                )
            self.pages.append(pages[::page_scale])

    def fill_(self, seed: int) -> None:
        """Fill every page with seeded keys, quantized as the indexer quantizes them."""
        if not self.pages:
            return
        generator = torch.Generator(device="cuda").manual_seed(seed)
        tokens, groups = self.tokens_per_block, self.head_dim // self.block
        key_bytes = tokens * self.head_dim
        pages_per_fill = max(1, _INDEX_KEY_FILL_TOKENS // tokens)
        for pages in self.pages:
            for start in range(0, pages.shape[0], pages_per_fill):
                view = pages[start : start + pages_per_fill]
                n = view.shape[0]
                keys = torch.randn(
                    (n, tokens, groups, self.block),
                    dtype=torch.bfloat16,
                    device=view.device,
                    generator=generator,
                ).float()
                amax = keys.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12)
                scale = _ue8m0(amax * _INV_E4M3_MAX)
                codes = (keys / scale).to(torch.float8_e4m3fn).view(torch.uint8)
                view[:, :key_bytes].copy_(codes.view(n, key_bytes))
                view[:, key_bytes:].copy_(scale.view(n, tokens * groups).view(torch.uint8))


def allocator_releases() -> Dict[str, int]:
    """This device's ``ALLOCATOR_RELEASE_STATS``."""
    stats = torch.cuda.memory_stats()
    return {name: int(stats.get(name, 0)) for name in ALLOCATOR_RELEASE_STATS}


def _gather_ranks(value: Dict[str, int]) -> List[Dict[str, int]]:
    """Every rank's ``value``, in rank order: a collective that every rank calls."""
    return mpi_comm().allgather(value) if global_mpi_size() > 1 else [value]


def check_no_allocator_release(case: str, before: Mapping[str, int]) -> None:
    """Raise on every rank if the allocator of any rank released memory or retried since ``before``.

    ``before`` is this rank's ``allocator_releases``. Every rank calls it at the same point: the
    ranks share their counts, so that a rank whose allocator stayed quiet raises too, instead of
    waiting at its next barrier for a rank that raised.
    """
    after = allocator_releases()
    risen = {name: after[name] - before[name] for name in before if after[name] > before[name]}
    by_rank = {rank: counts for rank, counts in enumerate(_gather_ranks(risen)) if counts}
    if by_rank:
        raise RuntimeError(
            f"case {case}: the CUDA caching allocator released memory or retried allocations "
            f"during the timed forwards (by rank: {by_rank}), so their times hold its "
            "synchronizations; leave the activations more memory beside the KV cache (a lower "
            "kv_cache_config.free_gpu_memory_fraction)"
        )


def _sampling_params(case: BreakdownCase) -> Optional[SamplingParams]:
    """The sampling params of ``case``'s requests; None when they decode greedily."""
    return SamplingParams(**dict(case.sampling)) if case.sampling else None


def _vocab_size(model: torch.nn.Module) -> int:
    config = model.model_config.pretrained_config
    for candidate in (config, getattr(config, "text_config", None)):
        size = getattr(candidate, "vocab_size", None)
        if size:
            return int(size)
    raise ValueError("the model's config has no vocab_size")


class BreakdownRunner:
    """This rank's engine, built as a serving worker builds it, and the cases' timed forwards."""

    def __init__(
        self,
        model: str,
        llm_args: TorchLlmArgs,
        *,
        seed: int,
        module_layers_per_kind: Optional[int] = DEFAULT_MODULE_LAYERS_PER_KIND,
    ) -> None:
        self.seed = seed
        self.llm_args = llm_args
        executor = None
        start = time.perf_counter()
        try:
            with _without_startup_warmup() as skipped:
                executor = create_py_executor(llm_args, checkpoint_dir=model, start_worker=False)
            if not isinstance(executor, PyExecutor):
                raise TypeError(
                    f"{model} builds a {type(executor).__name__}; the E2E breakdown times a "
                    "generation model's forwards"
                )
            if not any(engine is executor.model_engine for engine in skipped):
                raise RuntimeError(
                    "the executor no longer warms up its engine through ModelEngine.warmup, which "
                    "the E2E breakdown skips to warm up only the batches of its cases"
                )
        except BaseException:
            # A built executor holds GPU memory and communicators; release them before raising.
            if executor is not None:
                executor.shutdown()
            raise
        logger.info(
            f"E2E breakdown: engine built in {time.perf_counter() - start:.1f} s without the "
            "startup warmup"
        )
        self.executor = executor
        self._held_start = _HeldStart(executor.execution_stream)
        # The decode graphs replay into this recording's timestamp slots; it outlives them.
        self._graph_recording: Optional[breakdown.Recording] = None
        assert executor.model_engine is not None and executor.resource_manager is not None
        self.model_engine = executor.model_engine
        self.resource_manager = executor.resource_manager
        self.kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        mapping = self.model_engine.mapping
        # An attention-DP rank's own requests: the seed of its token ids is its own.
        self._ids_seed = seed + (mapping.tp_rank if mapping.enable_attention_dp else 0)
        runner: Any = self.model_engine._runner
        self._decoder = runner
        self._factory = runner._dummy_requests
        self._graphs = runner._graphs
        self._config = self._factory._config
        self.draft_len = get_static_draft_len(self._config.spec_config)
        self.tokens_per_decode_step = self._factory.get_runtime_tokens_per_gen_step(self.draft_len)
        spec_config = llm_args.speculative_config
        # A one-engine speculative decoding forward verifies the drafts and accepts some: this
        # rank's pinned acceptance (as its worker read it) and the token counts it allows.
        self.forced_acceptance: Optional[float] = None
        self._pinned_tokens: Optional[Tuple[int, ...]] = None
        # One-engine speculative decoding samples the step's tokens inside the forward.
        self._samples_in_forward = (
            spec_config is not None and spec_config.spec_dec_mode.use_one_engine()
        )
        if self._samples_in_forward:
            self.forced_acceptance = forced_acceptance(os.environ)
            if self.forced_acceptance > 0:
                self._pinned_tokens = pinned_tokens_per_step(self.forced_acceptance, self.draft_len)
        self._vocab_size = _vocab_size(self.model_engine.model)
        self._cache_regions = cache_regions(self.kv_cache_manager)
        self._index_keys = _IndexKeys(self.kv_cache_manager)
        self._batch_stack = contextlib.ExitStack()
        self._unchecked_input_ids = False
        # The decoder layers whose modules the probed forwards probe; the others are timed whole.
        self.module_layers = module_layers(self.layer_kinds(), module_layers_per_kind)
        logger.info(
            f"E2E breakdown: {len(self._cache_regions)} cache pools, "
            f"{sum(r.numel() for r in self._cache_regions) / (1 << 30):.2f} GiB, seeded random fill, "
            f"Gaussian index keys in {len(self._index_keys.pages)} DSA layers; module probes in "
            + (
                "every layer"
                if self.module_layers is None
                else f"layers {sorted(self.module_layers)}, every other layer timed whole"
            )
        )

    def layer_kinds(self) -> Dict[int, str]:
        """The ModelCore's ``breakdown_layer_kinds()``, or no kinds."""
        kinds = getattr(self.model_engine.model, "breakdown_layer_kinds", None)
        return {} if kinds is None else {int(k): str(v) for k, v in kinds().items()}

    def measure(
        self, cases: Sequence[BreakdownCase], *, iterations: int, warmup: int
    ) -> Dict[str, Dict[str, Any]]:
        """Warm up the cases, then every case's reference and probed forwards.

        Each value is one timed iteration's. The result is ``{case: {"forward_ms": [...],
        "probed_forward_ms": [...], "segments": [{"name", "layer", "ms": [...]}]}}``; under
        one-engine speculative decoding a decode case also has ``"tokens_per_step": [...]``, the
        tokens its requests emitted per unprobed step, on average.
        """
        self.warm_up(cases)
        start = time.perf_counter()
        reference: Dict[str, List[Forward]] = {}
        probed: Dict[str, List[Forward]] = {}
        tokens: Dict[str, List[float]] = {}
        decode = [case for case in cases if case.is_decode]
        with _without_gc():
            for case in decode:
                assert self._graph_recording is not None
                logger.info(f"E2E breakdown: {case.name}, unprobed graph replays")
                reference[case.name], tokens[case.name] = self._replays(
                    case, self._graph_recording, case.iterations or iterations, warmup
                )
            for case in cases:
                if not case.is_decode:
                    logger.info(f"E2E breakdown: {case.name}, eager forwards")
                    count = case.iterations or iterations
                    reference[case.name] = self._eager_forwards(case, True, count, warmup)
                    probed[case.name] = self._eager_forwards(case, False, count, warmup)
            if decode:
                logger.info("E2E breakdown: capturing the decode graphs with the probes")
                recording = self._capture_decode_graphs(bracket=False)
                for case in decode:
                    logger.info(f"E2E breakdown: {case.name}, probed graph replays")
                    probed[case.name], _ = self._replays(
                        case, recording, case.iterations or iterations, warmup
                    )
        logger.info(f"E2E breakdown: measured the cases in {time.perf_counter() - start:.1f} s")
        return {
            case.name: _case_result(reference[case.name], probed[case.name], tokens.get(case.name))
            for case in cases
        }

    def warm_up(self, cases: Sequence[BreakdownCase]) -> None:
        """Compile and tune the kernels of the cases' forwards, and capture their decode graphs.

        Each case's batch runs once eagerly, as in the startup warmup with the autotuner in tuning
        mode, which here profiles the tuning buckets of the shapes the forward reaches rather than
        every bucket up to the token bound: the timed forwards then dispatch the tactics a server
        tuned for their shapes. The decode graphs are captured with the forward's start and end
        probes only.
        """
        start = time.perf_counter()
        executor, engine = self.executor, self.model_engine
        model = engine.model
        if any(
            isinstance(getattr(module, "quant_method", None), MXFP8LinearMethod)
            for module in model.modules()
        ):
            raise NotImplementedError(
                "the E2E breakdown's warmup does not choose and tune the MXFP8 GEMM backends, as "
                "the startup warmup does"
            )
        tune = self.llm_args.enable_autotuner
        stream = executor.execution_stream
        stream.wait_stream(torch.cuda.current_stream())
        # As the executor runs its startup warmup.
        with (
            executor.warmup_scope(),
            torch.cuda.stream(stream),
            distributed_warmup_guard(executor.dist, executor.dist.mapping),
        ):
            warmup_named_allreduce_topologies(model)
            engine._configure_allreduce_tuning()
            if tune:
                AutoTuner.get().setup_distributed_state(engine.mapping, executor.dist)
            with (
                self._graphs.no_cuda_graph(),
                autotune(tune_mode=tune, skip_dynamic_tuning_buckets=True),
            ):
                for case in cases:
                    logger.info(f"E2E breakdown: {case.name}, warmup forward")
                    try:
                        batch, _ = (self._decode_batch if case.is_decode else self._prefill_batch)(
                            case
                        )
                        self._forward(batch)
                        torch.cuda.synchronize()
                    finally:
                        self.release_batch()
            if tune and runtime_hooks_of(model).merge_tuned_tactics_across_ranks:
                # Tensor-parallel peers dispatch the same tactic for a shape.
                AutoTuner.get().post_tune_merge_tactics()
            # The forwards reallocate the tuning's workspaces at their own sizes.
            clear_memory_buffers()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.empty_cache()
        if any(case.is_decode for case in cases):
            logger.info("E2E breakdown: capturing the decode graphs with the bracket probes")
            self._capture_decode_graphs(bracket=True)
        logger.info(
            f"E2E breakdown: warmed up the {len(cases)} cases in {time.perf_counter() - start:.1f} s"
        )

    def _forward(self, batch: ScheduledRequests) -> Any:
        with torch.cuda.stream(self.executor.execution_stream), torch.inference_mode():
            return self.model_engine.forward(
                batch,
                self.resource_manager,
                None,
                enable_spec_decode=self._config.is_spec_decode,
                runtime_draft_len=self.draft_len,
            )

    def _replays(
        self,
        case: BreakdownCase,
        recording: breakdown.Recording,
        iterations: int,
        warmup: int,
    ) -> Tuple[List[Forward], List[float]]:
        """Replay ``case``'s decode graph; the segments and the tokens per step of each timed replay.

        The GPUs of the ranks start every replay together (``_HeldStart``). The tokens per step
        (``_tokens_per_step``) are those of one-engine speculative decoding, and none without it.
        """
        batch, fed_ids = self._decode_batch(case)
        expected = (case.batch_size, 0, case.num_tokens(self.tokens_per_decode_step))
        try:
            forwards: List[Forward] = []
            tokens: List[float] = []
            expired = 0
            for iteration in range(warmup + iterations):
                self._held_start.hold()
                try:
                    with torch.cuda.stream(self.executor.execution_stream):
                        recording.reset()
                        outputs = self._forward(batch)
                    # Every rank has queued its replay.
                    mpi_barrier()
                finally:
                    expired += not self._held_start.release()
                replayed = recording.stamped()
                if len(replayed) != 1:
                    raise RuntimeError(
                        f"case {case.name}: {len(replayed)} captured forwards ran, not one CUDA "
                        "graph; a decode case replays the graph of its batch size"
                    )
                self._check(case, replayed[0], expected, recording, fed_ids, iteration == 0)
                emitted = self._tokens_per_step(case, outputs)
                if iteration >= warmup:
                    forwards.append(recording.segments(replayed[0]))
                    if emitted is not None:
                        tokens.append(emitted)
            held_late = [
                rank
                for rank, counts in enumerate(_gather_ranks({"expired": expired}))
                if counts["expired"]
            ]
            if held_late:
                raise RuntimeError(
                    f"case {case.name}: on ranks {held_late} a replay started when its GPU hold "
                    f"expired ({_HOLD_TIMEOUT_S:.0f} s), not when the ranks released their GPUs "
                    "together: the replay waited for the held GPU, or a rank reached the barrier "
                    "that late"
                )
            return forwards, tokens
        finally:
            self.release_batch()

    def _tokens_per_step(self, case: BreakdownCase, outputs: Any) -> Optional[float]:
        """The tokens a request of ``case`` emitted in the step that returned ``outputs``, on average.

        They are its accepted drafts and the target's token; None without one-engine speculative
        decoding. The step's outputs are read after it ran (``Recording.stamped`` synchronizes).
        Under a pinned acceptance every request must have emitted a count the pin allows.
        """
        if self.forced_acceptance is None:
            return None
        counts = outputs.get("new_tokens_lens") if isinstance(outputs, Mapping) else None
        if counts is None:
            raise RuntimeError(
                f"case {case.name}: the forward returned no new_tokens_lens, the tokens each "
                "request accepted"
            )
        emitted = counts[: case.batch_size].tolist()
        if self._pinned_tokens is not None and not set(emitted) <= set(self._pinned_tokens):
            raise RuntimeError(
                f"case {case.name}: the step's requests emitted {sorted(set(emitted))} tokens, "
                f"where {FORCE_ACCEPTED_TOKENS_ENV}={self.forced_acceptance} allows "
                f"{list(self._pinned_tokens)} of {self.draft_len} drafts and the target's token"
            )
        return sum(emitted) / len(emitted)

    def _eager_forwards(
        self, case: BreakdownCase, bracket: bool, iterations: int, warmup: int
    ) -> List[Forward]:
        """Run ``case``'s prefill chunk eagerly; the segments of each timed forward.

        The timed forwards must not make the caching allocator release memory or retry.
        """
        batch, fed_ids = self._prefill_batch(case)
        expected = (
            case.batch_size,
            case.batch_size,
            case.num_tokens(self.tokens_per_decode_step),
        )
        try:
            forwards = []
            releases: Mapping[str, int] = {}
            for iteration in range(warmup + iterations):
                if iteration == warmup:
                    releases = allocator_releases()
                _align_ranks()
                # On the forward's stream, which then clears the timestamp slots before its probes.
                with (
                    torch.cuda.stream(self.executor.execution_stream),
                    breakdown.recording(
                        captured=False, bracket=bracket, module_layers=self.module_layers
                    ) as recording,
                ):
                    self._forward(batch)
                ran = recording.forwards()
                if len(ran) != 1:
                    raise RuntimeError(
                        f"case {case.name}: {len(ran)} eager forwards recorded, not one; a prefill "
                        "case runs without CUDA graphs"
                    )
                self._check(case, ran[0], expected, recording, fed_ids, iteration == 0)
                if iteration >= warmup:
                    forwards.append(recording.segments(ran[0]))
            check_no_allocator_release(case.name, releases)
            return forwards
        finally:
            self.release_batch()

    def _check(
        self,
        case: BreakdownCase,
        forward: breakdown.RecordedForward,
        expected_shape: Tuple[int, int, int],
        recording: breakdown.Recording,
        fed_ids: torch.Tensor,
        check_inputs: bool,
    ) -> None:
        """The forward ran the case's batch with its sampling, and (``check_inputs``) its token ids."""
        if forward.shape != expected_shape:
            raise RuntimeError(
                f"case {case.name}: the forward ran (requests, context requests, tokens) "
                f"{forward.shape}, not {expected_shape}"
            )
        if self._samples_in_forward:
            # The step's sampling as the forward resolved it, for its graph key among others.
            greedy = self._decoder.spec_metadata.is_all_greedy_sample
            if greedy != (not case.sampling):
                raise RuntimeError(
                    f"case {case.name}: the forward's requests "
                    + ("decoded greedily" if greedy else "sampled")
                    + ", not as the case's requests "
                    + (f"sample ({dict(case.sampling)})" if case.sampling else "decode greedily")
                )
        if not check_inputs:
            return
        input_ids = recording.input_ids(forward)
        if input_ids is None:
            if not self._unchecked_input_ids:
                logger.warning(
                    "E2E breakdown: the ModelCore passes no input_ids to forward_start, so the "
                    "tool cannot check that the forwards ran the seeded token ids"
                )
                self._unchecked_input_ids = True
            return
        # The ids are read on another stream than the forward's.
        torch.cuda.synchronize()
        ran = input_ids[: fed_ids.numel()].to("cpu", torch.int32)
        if not torch.equal(ran, fed_ids):
            raise RuntimeError(
                f"case {case.name}: the forward's input_ids are not the seeded ids fed to its "
                "requests; the engine's input path no longer reads them from the requests"
            )

    def _random_ids(self, rows: int, columns: int) -> torch.Tensor:
        # The ranks of a tensor-parallel group draw the same ids: they run the same tokens.
        generator = torch.Generator().manual_seed(self._ids_seed)
        return torch.randint(
            0, self._vocab_size, (rows, columns), dtype=torch.int32, generator=generator
        )

    def _decode_batch(self, case: BreakdownCase) -> Tuple[ScheduledRequests, torch.Tensor]:
        """``case``'s generation requests and the token ids they feed.

        The requests are built as the decoder's CUDA graph warmup builds them, with ``kv_len``
        cached tokens each.
        """
        factory, config, rm = self._factory, self._config, self.resource_manager
        size = case.batch_size
        add_kwargs = {}
        if (
            "materialize_history"
            in inspect.signature(self.kv_cache_manager.add_dummy_requests).parameters
        ):
            add_kwargs["materialize_history"] = True
        # The history is cached; the request's one input token comes on top of it.
        requests = self.kv_cache_manager.add_dummy_requests(
            list(range(size)),
            token_nums=[case.kv_len + 1] * size,
            is_gen=True,
            max_num_draft_tokens=self.tokens_per_decode_step - 1,
            kv_reserve_draft_tokens=config.max_draft_loop_tokens,
            use_mrope=config.use_mrope,
            max_beam_width=config.max_beam_width,
            draft_kv_cache_manager=get_draft_kv_cache_manager(config.spec_config, rm),
            capture_sampling_params=_sampling_params(case),
            **factory._dummy_request_kwargs(rm, size),
            **add_kwargs,
        )
        if requests is None:
            raise RuntimeError(
                f"case {case.name}: no KV cache for {size} requests of {case.kv_len} cached "
                "tokens; raise kv_cache_config"
            )
        batch = ScheduledRequests()
        batch.generation_requests = requests
        batch = factory.finish_cuda_graph_warmup_request(batch, rm, size, self.draft_len)
        if batch is None:
            raise RuntimeError(f"case {case.name}: the dummy requests' other resources do not fit")
        batch = self._batch_stack.enter_context(factory.release_batch_context(batch, rm))
        # The engine reads a generation request's input from its last token and draft tokens.
        ids = self._random_ids(size, self.tokens_per_decode_step)
        fed = []
        for request, row in zip(batch.generation_requests, ids.tolist()):
            request.get_last_tokens = lambda beam=0, token=row[0]: token
            request.py_draft_tokens = row[1 : 1 + len(request.py_draft_tokens or [])]
            fed += [row[0], *request.py_draft_tokens]
        self._fill_caches()
        return batch, torch.tensor(fed, dtype=torch.int32)

    def _prefill_batch(self, case: BreakdownCase) -> Tuple[ScheduledRequests, torch.Tensor]:
        """``case``'s context requests and the token ids they feed.

        The requests are built as the engine's general warmup builds them, each computing prompt
        tokens ``[kv_len, kv_len + input_len)``.
        """
        config, rm = self._config, self.resource_manager
        size = case.batch_size
        prompt_len = case.kv_len + case.input_len
        requests = self.kv_cache_manager.add_dummy_requests(
            list(range(size)),
            token_nums=[prompt_len] * size,
            is_gen=False,
            max_num_draft_tokens=config.max_total_draft_tokens,
            kv_reserve_draft_tokens=config.max_draft_loop_tokens,
            use_mrope=config.use_mrope,
            draft_kv_cache_manager=get_draft_kv_cache_manager(config.spec_config, rm),
            capture_sampling_params=_sampling_params(case),
        )
        if requests is None:
            raise RuntimeError(
                f"case {case.name}: no KV cache for {size} requests of {prompt_len} tokens; "
                "raise kv_cache_config"
            )
        # The engine reads a context chunk's input from the request's prompt tokens.
        ids = self._random_ids(size, prompt_len)
        for request, row in zip(requests, ids.tolist()):
            request.context_current_position = case.kv_len
            request.context_chunk_size = case.input_len
            request.get_tokens_range = lambda beam, begin, end, tokens=row: tokens[begin:end]
        batch = ScheduledRequests()
        batch.reset_context_requests(requests)
        batch = self._batch_stack.enter_context(self._factory.release_batch_context(batch, rm))
        spec_resource_manager = rm.get_resource_manager(ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            spec_resource_manager.add_dummy_requests(request_ids=list(range(size)))
        static_draft_len = get_static_draft_len(config.spec_config)
        resolve_draft_len(
            config.spec_config,
            batch,
            max_draft_len=config.max_draft_len,
            static_draft_len=static_draft_len,
            draft_len=static_draft_len,
        )
        self._fill_caches()
        return batch, ids[:, case.kv_len :].reshape(-1)

    def _fill_caches(self) -> None:
        """Fill every cache pool with seeded random bytes, then the DSA index keys.

        The index keys are seeded keys as the indexer writes them (``_IndexKeys``). Both fills run
        on the stream of the forwards that read the caches; it first waits for the caller's stream,
        on which the batch's requests set up their resources.
        """
        stream = self.executor.execution_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fill_random_(self._cache_regions, self.seed)
            self._index_keys.fill_(self.seed)

    def _capture_decode_graphs(self, *, bracket: bool) -> breakdown.Recording:
        """Capture the decode cases' CUDA graphs in place of any captured before.

        With ``bracket`` the graphs fire the forward's start and end probes only, else the probes
        of every layer and the module probes of ``module_layers``. Graph warmup builds its requests
        in an empty KV cache, so CUDA graph padding requests are freed first (releasing the graphs
        would only forget them) and allocated again afterwards.
        """
        executor = self.executor
        graph_runner = self._graphs.cuda_graph_runner
        torch.cuda.synchronize()
        padding = graph_runner.release_padding_dummies(self.resource_manager)
        self.model_engine._release_cuda_graphs()
        # Its graphs are gone.
        self._graph_recording = None
        stream = executor.execution_stream
        stream.wait_stream(torch.cuda.current_stream())
        # As the executor runs its startup warmup.
        with (
            executor.warmup_scope(),
            torch.cuda.stream(stream),
            breakdown.recording(
                captured=True, bracket=bracket, module_layers=self.module_layers
            ) as recording,
            distributed_warmup_guard(executor.dist, executor.dist.mapping),
        ):
            self._graphs.warmup_and_capture(self.resource_manager)
        torch.cuda.current_stream().wait_stream(stream)
        graph_runner.restore_padding_dummies(self.resource_manager, padding)
        self._graph_recording = recording
        return recording

    def release_batch(self) -> None:
        self._batch_stack.close()
        self._batch_stack = contextlib.ExitStack()

    def shutdown(self) -> None:
        self.release_batch()
        self.executor.shutdown()
        self._graph_recording = None
        self._held_start.close()


def _case_result(
    reference: List[Forward], probed: List[Forward], tokens_per_step: Optional[List[float]] = None
) -> Dict[str, Any]:
    layout = [(segment.name, segment.layer) for segment in probed[0]]
    for forward in probed[1:]:
        if [(segment.name, segment.layer) for segment in forward] != layout:
            raise RuntimeError("the probed forwards of a case fired different probes")
    result: Dict[str, Any] = {
        "forward_ms": [sum(segment.ms for segment in forward) for forward in reference],
        "probed_forward_ms": [sum(segment.ms for segment in forward) for forward in probed],
        "segments": [
            {"name": name, "layer": layer, "ms": [forward[i].ms for forward in probed]}
            for i, (name, layer) in enumerate(layout)
        ],
    }
    if tokens_per_step:
        result["tokens_per_step"] = tokens_per_step
    return result
