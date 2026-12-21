# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the engine of a serving configuration on each rank and time the forwards of the cases.

Each rank builds its executor with ``create_py_executor``, as a serving worker does. The executor
comes from the serving configuration with the settings of ``cases.engine_llm_args`` and no KV
cache estimation. Under ``load_format: DUMMY``, the breakdown module of the ModelCore gives the
dummy weights their state (``_with_dummy_state``). The engine skips its startup warmup, which
prepares each batch shape that a server can run. The tool warms up the batches of the cases
instead. Each batch runs one time eagerly, which compiles its kernels, while the autotuner tunes
the shapes that the forward reaches. Then the engine captures the CUDA graphs of the decode cases
with only the start and end probes of the forward. Their replays give the reference time of each
decode case.

Each case runs untimed forwards of its own before the timed forwards. Prefill cases run eagerly,
one time with a bracket recording and one time with the probes. Then the engine captures the
decode graphs again with the probes, and their replays give the breakdowns of the decode cases.
The probes time each decoder layer, and the modules of a few layers of each layer kind
(``cases.module_layers``). A probed graph runs the kernels of its reference graph and the probes.
On some rank, the reference replays of a decode case can take longer than its probed replays.
Then the tool times the reference again, on graphs that it captures again with the start and end
probes. It does this a maximum of two times and keeps the timing that took less time.

A pass of the kernel's memory compaction moves pages of the host memory for some seconds, and the
forwards during the pass can take longer. Thus each timing of an input set starts when the
compaction counter of each host is still, and repeats if the counter rose (``_Compaction``).

Each timed forward starts after a barrier across the GPUs of the ranks (``_StartBarrier``). Thus
the segments of a rank do not hold most of its wait for a rank that started later. A prefill
forward runs the barrier at its start probe, when the GPUs are idle. A decode graph runs the
barrier just before the replay, outside the graph. Thus the work of the graph before its start
probe still spreads the starts of the ranks. On each rank, the barrier and the full replay are
queued behind a hold of its GPU. The ranks release their holds together.

A case runs ``samples`` input sets, one after the other, with different seeds. Each set starts from
the cache contents that the ``cache_fill`` of the case sets, and feeds seeded random token ids.
With ``decode_inputs: model``, each warmup replay of a decode set feeds the tokens that the model
made in the replay before (``_feed_model_tokens``). Thus the timed replays run the token that the
target accepted and the drafts of the drafter, as in serving.
With ``random``, the cache contents are seeded random bytes in each cache pool, then seeded
Gaussian DSA index keys. The tool quantizes these keys as the indexer quantizes its keys. With
``zeros``, the pools and the index keys hold zeros. With ``prefill``, they first hold zeros. Then
the model writes the caches of the cached tokens with its prefill of seeded random prompts
(``BreakdownRunner._model_fill``). Then the tool sets the accepted-draft counts of the recurrent
state slots as the forced acceptance sets them (``_AcceptedDrafts``). Thus the data-dependent
kernels (MoE routing, sparse attention selection) see different inputs in each set. The timed
values of a case are those of all its sets. The tool checks that each forward ran the seeded ids.
The ranks of a tensor-parallel group run the same ids. Under attention DP, each rank runs the
batch of the case as its own batch, with ids of its own. Thus the experts see the tokens of all the
ranks, as in serving. A DFlash2 drafter maps each dummy request to its dummy slot, whose history is
zero. Thus the drafter part of a step costs less than in serving.

Data files (``data_files``) can replace the data that the tool makes. The input files of a set give
the lengths and the token ids of its requests. The KV cache files of a set give the contents of
their caches. The tool writes these contents when it builds the batch of the set, in place of the
cache fill. The checks of the token ids then check the ids of the input files.

Under one-engine speculative decoding, the random draft tokens match none of the tokens of the
target. Thus the decode cases need a pinned acceptance of their steps
(``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``), as perf-sanity pins it. Without it, the tool
does not run them. The engine forces the acceptance only of the drafts that the drafter made in
the step before. Thus the tool marks the draft tokens of each decode request as such drafts, as
in a served step. The tool checks that the requests of each replayed step accepted a pinned
count, and it reports the tokens for each step.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import os
import threading
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, TypeVar

import torch
from cuda.bindings import driver

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.distributed.ops import allgather, warmup_named_allreduce_topologies
from tensorrt_llm._torch.memory_buffer_utils import clear_memory_buffers
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm._torch.pyexecutor import model_loader
from tensorrt_llm._torch.pyexecutor.config_utils import is_decode_only
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import AutotunerWarmupMode
from tensorrt_llm._torch.pyexecutor.hang_detector import distributed_warmup_guard
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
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
from tensorrt_llm.executor._load_balance_env import LAUNCH_QUEUES_ENV, configure_moe_launch_queues
from tensorrt_llm.executor.base_worker import _init_hf_modules
from tensorrt_llm.executor.mpi_session import MpiPoolSession, set_mpi_session_cpp
from tensorrt_llm.executor.utils import create_mpi_comm_session, get_spawn_proxy_process_env
from tensorrt_llm.llmapi.llm_args import LoadFormat, TorchLlmArgs, update_llm_args_with_extra_dict
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.llmapi.utils import configure_cpu_affinity
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import cache_regions, fill_random_

from .cases import (
    CONSECUTIVE_IDS,
    DEFAULT_MODULE_LAYERS_PER_KIND,
    FORCE_ACCEPTED_TOKENS_ENV,
    MODEL_INPUTS,
    PREFILL_FILL,
    BreakdownCase,
    check_model_data,
    check_pinned_acceptance,
    engine_llm_args,
    forced_acceptance,
    module_layers,
    pinned_tokens_per_step,
)
from .data_files import (
    READ_ERRORS,
    DataFiles,
    Inputs,
    page_regions,
    read_inputs,
    read_kv_cache,
    restore_kv_cache,
)
from .instrument import check_forward, instrument
from .recording import RecordedForward, Recording, Segment
from .spec import breakdown_module

#: One iteration of a case: its segments in forward order.
Forward = List[Segment]

#: The counters of the CUDA caching allocator that increase when it gives memory back to the driver.
#: They also increase when it frees its cache and tries an allocation again. A timed forward must
#: not make these synchronizing calls.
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
    breakdown_dir: Optional[str]
    data: DataFiles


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
    data: Optional[DataFiles] = None,
) -> TorchLlmArgs:
    """The engine's llm_args, from a serving configuration and the breakdown's settings.

    ``config`` is what ``trtllm-serve --config`` reads, for the checkpoint directory ``model``; the
    breakdown's settings are those of ``cases.engine_llm_args``. ``data`` holds the directories of
    the data files that replace the data of the cases.
    """
    data = data or DataFiles()

    def llm_args(overrides: Mapping[str, Any]) -> TorchLlmArgs:
        merged = update_llm_args_with_extra_dict(
            {"model": model, "backend": "pytorch"}, dict(overrides)
        )
        return TorchLlmArgs(**merged)

    serving = llm_args(config)
    spec_config = serving.speculative_config
    tokens_per_decode_step = 1 if spec_config is None else spec_config.tokens_per_gen_step
    one_engine = spec_config is not None and spec_config.spec_dec_mode.use_one_engine()
    # The configuration's overrides take precedence over the environment of this process.
    environment = {**os.environ, **(serving.env_overrides or {})}
    check_pinned_acceptance(
        cases,
        one_engine_spec_decode=one_engine,
        forced=forced_acceptance(environment),
    )
    check_model_data(
        cases,
        load_format=load_format,
        input_files=data.inputs is not None,
        cache_files=data.kv_cache is not None,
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
    # Each rank reads the pinned acceptance from its environment, which ``_rank_environment`` sets
    # from these overrides. Thus the external MPI processes of ``trtllm-llmapi-launch``, which do
    # not have the environment of this process, also run the acceptance that the check passed.
    if FORCE_ACCEPTED_TOKENS_ENV in environment:
        args.env_overrides = {
            **(args.env_overrides or {}),
            FORCE_ACCEPTED_TOKENS_ENV: environment[FORCE_ACCEPTED_TOKENS_ENV],
        }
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
    breakdown_dir: Optional[str] = None,
    data: Optional[DataFiles] = None,
) -> List[Dict[str, Any]]:
    """Measure ``cases`` on every rank of the engine ``config`` builds; one result per rank.

    The ranks are the ranks of the launcher that a serving LLM uses: the external MPI processes of
    ``trtllm-llmapi-launch``, or MPI workers on this node. A single-rank engine runs in this
    process. ``log_level`` applies to this process and to rank 0. The other ranks keep their log
    level. The tool probes the modules of ``module_layers_per_kind`` layers of each layer kind, or
    of each layer if None (``cases.module_layers``). The breakdown module of the target is in
    ``breakdown_dir`` (``spec.breakdown_module``). Without one, the tool times only whole forwards.
    The input sets read the data files in the directories of ``data`` (``data_files``). The tool
    checks that each of these files is there before it builds the engine.
    """
    _set_log_level(log_level)
    data = data or DataFiles()
    llm_args = build_llm_args(model, config, cases, load_format=load_format, data=data)
    world_size = llm_args.parallel_config.world_size
    missing = data.missing(cases, world_size)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} data files of the input sets of the cases on {world_size} ranks are "
            f"not there, among them {missing[:4]}"
        )
    spec = RankSpec(
        model,
        llm_args,
        tuple(cases),
        iterations,
        warmup,
        seed,
        log_level,
        module_layers_per_kind,
        breakdown_dir,
        data,
    )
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
            breakdown_dir=spec.breakdown_dir,
            data=spec.data,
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
def _with_dummy_state(breakdown_dir: Optional[str]) -> Iterator[List[torch.nn.Module]]:
    """Build executors whose dummy weights get the dummy state of the breakdown module of the ModelCore.

    Under ``load_format: DUMMY``, the engine fills each weight with small random values
    (``model_loader.initialize_dummy_weights``). After that fill, this context calls the
    ``initialize_dummy_state`` function of the breakdown module in ``breakdown_dir``, if it has
    one (``spec.breakdown_module``). That function gives the weights the values and the derived
    state that the forward needs. The context yields the ModelCores that got this state.
    """
    initialized: List[torch.nn.Module] = []
    fill = model_loader.initialize_dummy_weights
    signature = inspect.signature(fill)

    def initialize(model: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        fill(model, *args, **kwargs)
        initialize_state = getattr(
            breakdown_module(model, breakdown_dir), "initialize_dummy_state", None
        )
        if initialize_state is None:
            return
        arguments = signature.bind(model, *args, **kwargs)
        arguments.apply_defaults()
        initialize_state(model, seed=arguments.arguments["seed"])
        initialized.append(model)

    model_loader.initialize_dummy_weights = initialize
    try:
        yield initialized
    finally:
        model_loader.initialize_dummy_weights = fill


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
    """Start the ranks' next eager forward once their GPUs are idle."""
    torch.cuda.synchronize()
    mpi_barrier()


class _StartBarrier:
    """A barrier across the ranks on the GPU, which each timed forward runs before it starts.

    An eager forward runs the barrier at its start probe. A decode graph runs it just before the
    replay, because in a graph its collective can change the times of the layers of the graph. The
    barrier all-gathers one word over the tensor-parallel group, on the stream that calls it. This
    group holds each rank of the engine, because ``build_llm_args`` refuses pipeline and context
    parallelism. The next work of the stream starts when the GPU of each rank has reached the
    barrier. The first call, here, sets up the communicator of the group.
    """

    def __init__(self, mapping: Any) -> None:
        self._mapping = mapping
        self._word = torch.zeros(1, dtype=torch.int32, device="cuda")
        self()
        torch.cuda.synchronize()

    def __call__(self) -> None:
        allgather(self._word, self._mapping, dim=0)


#: How long a GPU stays held before it starts its queued work anyway (``_HeldStart``).
_HOLD_TIMEOUT_S = 10.0

#: How many more times a decode case's reference is timed while it took longer than its probed
#: forwards (``BreakdownRunner.measure``).
_REFERENCE_RETRIES = 2

#: The ``/proc/vmstat`` counter of the pages that the kernel's memory compaction isolated.
_COMPACTION_COUNTER = "compact_isolated"
#: How long the counter must stay the same before the tool times an input set (``_Compaction``).
_COMPACTION_STILL_S = 1.0
#: How long a rank waits for the counter to stay the same before the ranks stop the waits.
_COMPACTION_WAIT_S = 60.0
#: How often a waiting rank reads the counter.
_COMPACTION_POLL_S = 0.05
#: How many more times the tool times an input set if compaction isolated pages during its timing.
_COMPACTION_RETRIES = 2

_T = TypeVar("_T")

#: The step between the seeds of two input sets of a case. Set 0 has the seeds of the tool's seed.
_SET_SEED_STEP = 1 << 16
#: The offset of the seeds of the prompts that the model prefills for the decode cases.
_PROMPT_SEED_OFFSET = 1 << 15


def _check_cu(error: Any, call: str) -> None:
    if error != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{call} failed: {error!r}")


class _HeldStart:
    """Starts the GPUs of the ranks together on work that each rank queued while its GPU was held.

    ``hold`` makes the stream wait for a word in pinned, device-mapped host memory. Thus the work
    that the host queues on the stream next also waits. ``release`` writes the word. The ranks hold
    their GPUs and queue the start barrier (``_StartBarrier``) and the replay of a decode graph.
    Then they meet at a host barrier and release their GPUs. Thus each GPU starts with the full
    replay queued. A rank whose host launches its replay later does not delay its collectives.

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

    Each page of an index-key pool holds the E4M3 keys of ``tokens_per_block`` tokens, then their
    FP32 scales, one for each ``quant_block_size`` elements. The pages of a layer are each
    ``indexer_k_cache_page_scale``-th page of its pool. ``fill_`` draws each key element from
    N(0, 1) in BF16, the dtype of the keys that the indexer quantizes. Then it quantizes each block
    as the indexer does: E4M3 codes with a UE8M0 scale. The scale is ``max(amax, 1e-12) / 448``,
    rounded up to a power of two. The logits of the indexer and the cost of its top-k selection
    follow the distribution of the keys. Random bytes would make the FP32 scales span dozens of
    decades.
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


class _AcceptedDrafts:
    """The accepted-draft counts of the recurrent state slots, as a served step sets them.

    Under speculative decoding, a recurrent cache manager can keep the number of drafts that the
    last verify step of each state slot accepted (``prev_num_accepted_tokens``). The next verify
    step of the slot first applies the cached updates of these drafts to its state. The counts are
    int32 values in the cache pools, thus the random fill gives counts that no step writes. The
    engine does not write the counts of dummy requests, which the tool's requests are. ``fill_``
    sets each count as a served step under the forced acceptance ``forced`` does: ``int(forced)``,
    plus one with the probability ``forced - int(forced)``, and a maximum of ``draft_len``. Without
    a forced acceptance, the tool runs no decode case, and the counts are 0, as for new requests.
    """

    def __init__(self, kv_cache_manager: Any) -> None:
        self.counts: List[torch.Tensor] = []
        layer_cache = getattr(kv_cache_manager, "mamba_layer_cache", None)
        if layer_cache is None:
            return
        for layer in getattr(kv_cache_manager, "mamba_pp_layers", None) or ():
            counts = getattr(layer_cache(layer), "prev_num_accepted_tokens", None)
            # The layers can share one count for each slot.
            if counts is not None and all(c.data_ptr() != counts.data_ptr() for c in self.counts):
                self.counts.append(counts)

    def fill_(self, seed: int, forced: Optional[float], draft_len: int) -> None:
        """Set each count as a served step under the forced acceptance ``forced`` sets it."""
        if not forced or forced <= 0:
            for counts in self.counts:
                counts.zero_()
            return
        generator = torch.Generator(device="cuda").manual_seed(seed)
        whole = int(forced)
        for counts in self.counts:
            draws = torch.rand(counts.shape, device=counts.device, generator=generator)
            more = (draws < forced - whole).to(counts.dtype)
            counts.copy_((more + whole).clamp_(max=draft_len))


def allocator_releases() -> Dict[str, int]:
    """This device's ``ALLOCATOR_RELEASE_STATS``."""
    stats = torch.cuda.memory_stats()
    return {name: int(stats.get(name, 0)) for name in ALLOCATOR_RELEASE_STATS}


def _gather_ranks(value: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every rank's ``value``, in rank order: a collective that every rank calls."""
    return mpi_comm().allgather(value) if global_mpi_size() > 1 else [value]


def _mean_forward_ms(forwards: List[Forward]) -> float:
    return sum(sum(segment.ms for segment in forward) for forward in forwards) / len(forwards)


def _slower_references(
    cases: Sequence[BreakdownCase],
    reference: Mapping[str, List[Forward]],
    probed: Mapping[str, List[Forward]],
) -> List[BreakdownCase]:
    """The cases whose reference forwards took longer than their probed forwards on some rank.

    A collective that every rank calls: the ranks decide together.
    """
    slower = {
        case.name: _mean_forward_ms(reference[case.name]) > _mean_forward_ms(probed[case.name])
        for case in cases
    }
    gathered = _gather_ranks(slower)
    return [case for case in cases if any(rank[case.name] for rank in gathered)]


def _faster(forwards: List[Forward], than: List[Forward]) -> bool:
    """Whether ``forwards`` took less time than ``than`` on the slowest rank.

    A collective that every rank calls: the ranks decide together.
    """
    gathered = _gather_ranks(
        {"forwards": _mean_forward_ms(forwards), "than": _mean_forward_ms(than)}
    )
    return max(rank["forwards"] for rank in gathered) < max(rank["than"] for rank in gathered)


def _compacted_pages() -> Optional[int]:
    """The pages that memory compaction isolated since boot; None without the counter."""
    try:
        with open("/proc/vmstat", encoding="ascii") as stats:
            for line in stats:
                name, _, value = line.partition(" ")
                if name == _COMPACTION_COUNTER:
                    return int(value)
    except (OSError, ValueError):
        return None
    return None


class _Compaction:
    """Times each input set while the kernel's memory compaction isolates no pages on the hosts.

    A pass of the compaction moves pages of the memory of a host for some seconds. The forwards
    that run during the pass can take longer, on the host and on the GPU. Linux counts the pages
    that the compaction isolates (``_COMPACTION_COUNTER``). Before each timing of an input set,
    each rank waits until the counter of its host stays the same for ``_COMPACTION_STILL_S``. If
    the counter of a rank changed during the timed forwards, the ranks time the set again. They do
    this a maximum of ``_COMPACTION_RETRIES`` times and keep the timing with the fewest isolated
    pages. If a host has no counter, the ranks time each set one time. After a wait of more than
    ``_COMPACTION_WAIT_S`` on a rank, they also stop the waits. Each method but ``read`` is a
    collective that every rank calls.
    """

    def __init__(self) -> None:
        self._count = _compacted_pages()
        # The time since which the counter of this host has had the value ``_count``.
        self._still_since = time.monotonic()
        counted = _gather_ranks({"counted": self._count is not None})
        self.enabled = all(rank["counted"] for rank in counted)
        if not self.enabled:
            logger.info(
                f"E2E breakdown: a host has no {_COMPACTION_COUNTER} in /proc/vmstat; the tool "
                "times each input set one time, without a wait for memory compaction"
            )
        self.waited_s = 0.0
        self.timed_again = 0

    def read(self) -> Optional[int]:
        """The counter of this host; a changed value starts a new still time."""
        count = _compacted_pages()
        if count != self._count:
            self._count, self._still_since = count, time.monotonic()
        return count

    def _wait(self) -> None:
        """Wait until the counter of each host stays the same for ``_COMPACTION_STILL_S``."""
        start = time.monotonic()
        late = False
        self.read()
        while time.monotonic() - self._still_since < _COMPACTION_STILL_S:
            if time.monotonic() - start > _COMPACTION_WAIT_S:
                late = True
                break
            time.sleep(_COMPACTION_POLL_S)
            self.read()
        gathered = _gather_ranks({"late": late, "waited_s": time.monotonic() - start})
        waited = max(rank["waited_s"] for rank in gathered)
        self.waited_s += waited
        late_ranks = [rank for rank, value in enumerate(gathered) if value["late"]]
        if late_ranks:
            self.enabled = False
            logger.warning(
                f"E2E breakdown: on ranks {late_ranks}, memory compaction isolated pages for more "
                f"than {_COMPACTION_WAIT_S:.0f} s; the tool times the next input sets without a "
                "wait"
            )
        elif waited > _COMPACTION_POLL_S:
            logger.info(f"E2E breakdown: waited {waited:.1f} s for memory compaction to stop")

    def timed(self, what: str, timing: Callable[[bool], Tuple[_T, Optional[int]]]) -> _T:
        """The result of a ``timing`` with no isolated pages, or else of the one with the fewest.

        ``timing(first)`` times the input set one time. It gives its result and the counter of this
        host (``read``) at the start of its timed forwards. ``first`` is False when ``timing`` times
        the set again.
        """
        if not self.enabled:
            return timing(True)[0]
        best: Optional[Tuple[int, _T]] = None
        for attempt in range(1 + _COMPACTION_RETRIES):
            self._wait()
            if not self.enabled:
                if best is None:
                    return timing(True)[0]
                logger.warning(
                    f"E2E breakdown: {what}: the tool keeps the timing with {best[0]} pages"
                )
                return best[1]
            if attempt:
                self.timed_again += 1
            result, start = timing(attempt == 0)
            end = self.read()
            risen = end - start if end is not None and start is not None else 0
            most = max(rank["risen"] for rank in _gather_ranks({"risen": risen}))
            if best is None or most < best[0]:
                best = (most, result)
            if most == 0:
                return result
            if attempt < _COMPACTION_RETRIES:
                logger.info(
                    f"E2E breakdown: {what}: memory compaction isolated {most} pages of a host "
                    "during the timed forwards; timing them again"
                )
        assert best is not None
        logger.warning(
            f"E2E breakdown: {what}: memory compaction isolated pages during each of "
            f"{1 + _COMPACTION_RETRIES} timings; the tool keeps the timing with {best[0]} pages"
        )
        return best[1]


def _raise_on_every_rank(error: Optional[RuntimeError]) -> None:
    """Raise on every rank if a rank's checks raised ``error``: a collective that every rank calls.

    A rank whose own checks passed raises the first failed rank's error too, instead of waiting at
    its next barrier for a rank that raised.
    """
    gathered = _gather_ranks({"error": None if error is None else str(error)})
    failed = [rank for rank, value in enumerate(gathered) if value["error"] is not None]
    if not failed:
        return
    if error is not None and failed[0] == global_mpi_rank():
        raise error
    raise RuntimeError(f"on ranks {failed}: {gathered[failed[0]]['error']}")


def check_no_allocator_release(case: str, before: Mapping[str, int]) -> None:
    """Raise on every rank if the allocator of any rank released memory or retried since ``before``.

    ``before`` is the ``allocator_releases`` of this rank. Each rank calls this function at the
    same point. The ranks share their counts. Thus a rank whose allocator stayed quiet also raises
    the error. It does not wait at its next barrier for a rank that raised the error.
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
    """The sampling params of ``case``'s requests; None when the case sets none."""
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
        breakdown_dir: Optional[str] = None,
        data: Optional[DataFiles] = None,
    ) -> None:
        self.seed = seed
        self.llm_args = llm_args
        # The directories of the data files that replace the data that the tool makes.
        self._data = data or DataFiles()
        executor = None
        start = time.perf_counter()
        try:
            with (
                _without_startup_warmup() as skipped,
                _with_dummy_state(breakdown_dir) as initialized,
            ):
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
            model_core = executor.model_engine.model
            if (
                llm_args.load_format == LoadFormat.DUMMY
                and hasattr(breakdown_module(model_core, breakdown_dir), "initialize_dummy_state")
                and not any(core is model_core for core in initialized)
            ):
                raise RuntimeError(
                    "the engine no longer fills dummy weights through model_loader.initialize_dummy_weights, "
                    "after which the E2E breakdown gives the ModelCore its dummy state"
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
        self._graph_recording: Optional[Recording] = None
        assert executor.model_engine is not None and executor.resource_manager is not None
        self.model_engine = executor.model_engine
        self.resource_manager = executor.resource_manager
        self.kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        mapping = self.model_engine.mapping
        self._start_barrier = _StartBarrier(mapping)
        self._compaction = _Compaction()
        # An attention-DP rank's own requests: the seed of its token ids is its own.
        self._attention_dp = bool(mapping.enable_attention_dp)
        self._ids_seed = seed + (mapping.tp_rank if self._attention_dp else 0)
        runner: Any = self.model_engine._runner
        self._decoder = runner
        self._factory = runner._dummy_requests
        self._graphs = runner._graphs
        self._config = self._factory._config
        self.draft_len = get_static_draft_len(self._config.spec_config)
        self.tokens_per_decode_step = self._factory.get_runtime_tokens_per_gen_step(self.draft_len)
        spec_config = llm_args.speculative_config
        # A forward of one-engine speculative decoding verifies the drafts and accepts some of them.
        # These are the pinned acceptance of this rank, as its worker read it, and the token counts
        # that it allows.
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
        self._accepted_drafts = _AcceptedDrafts(self.kv_cache_manager)
        # The chunks of the model's prefill end on the pages of the KV cache.
        self._tokens_per_block = int(getattr(self.kv_cache_manager, "tokens_per_block", 1) or 1)
        # The seconds of each case's model fills on this rank (``cache_fill: prefill``).
        self._fill_seconds: Dict[str, float] = defaultdict(float)
        self._batch_stack = contextlib.ExitStack()
        self._unchecked_input_ids = False
        # The segments of the ModelCore's forward and the calls where they start.
        module = breakdown_module(model_core, breakdown_dir)
        self.spec = None if module is None else module.breakdown_spec(model_core)
        if module is None:
            logger.info(
                f"E2E breakdown: no breakdown module of {type(model_core).__module__} in "
                f"{breakdown_dir}; the tool times only whole forwards"
            )
        else:
            logger.info(f"E2E breakdown: breakdown module {module.__file__}")
        # The decoder layers whose modules the probed forwards probe; the others are timed whole.
        self.module_layers = module_layers(
            self.layer_kinds(),
            module_layers_per_kind,
            () if self.spec is None else self.spec.whole_kinds,
        )
        logger.info(
            f"E2E breakdown: {len(self._cache_regions)} cache pools, "
            f"{sum(r.numel() for r in self._cache_regions) / (1 << 30):.2f} GiB, filled as each "
            f"case sets, index keys in {len(self._index_keys.pages)} DSA layers, forced "
            f"accepted-draft counts in {len(self._accepted_drafts.counts)} recurrent caches; "
            "module probes in "
            + (
                "every layer"
                if self.module_layers is None
                else f"layers {sorted(self.module_layers)}, every other layer timed whole"
            )
        )
        if self._data.inputs is not None:
            logger.info(
                f"E2E breakdown: the input sets read the input files in {self._data.inputs}"
            )
        if self._data.kv_cache is not None:
            # A KV cache manager whose pages the files cannot hold raises here, before any case.
            layout = page_regions(self.kv_cache_manager)
            logger.info(
                f"E2E breakdown: the input sets read the KV cache files in {self._data.kv_cache}, "
                f"of {len(layout)} layer groups with {[len(regions) for regions in layout]} regions"
            )

    def layer_kinds(self) -> Dict[int, str]:
        """The layer kinds of the breakdown spec of the ModelCore, or no kinds."""
        if self.spec is None:
            return {}
        return {int(k): str(v) for k, v in self.spec.layer_kinds.items()}

    def measure(
        self, cases: Sequence[BreakdownCase], *, iterations: int, warmup: int
    ) -> Dict[str, Dict[str, Any]]:
        """Warm up the cases, then every case's reference and probed forwards.

        On some rank, the reference forwards of a decode case can take longer than its probed
        forwards. Then the tool times the reference forwards again, on new bracket graphs. It does
        this a maximum of ``_REFERENCE_RETRIES`` times and keeps the timing that took less time on
        the slowest rank. Each timing of an input set waits for the kernel's memory compaction to
        stop, and repeats if the compaction isolated pages (``_Compaction``). Each value is the
        value of one timed iteration. The values of the input sets of a case follow each other, the
        same number for each set. The result is ``{case: {"samples": n, "forward_ms": [...],
        "probed_forward_ms": [...], "segments": [{"name", "layer", "ms": [...]}]}}``. Under
        one-engine speculative decoding, a decode case also has ``"tokens_per_step": [...]``: the
        mean tokens that its requests emitted in each step without probes. A case of
        ``cache_fill: prefill`` also has ``"cache_fill_s"``: the time of its model fills on this
        rank.
        """
        self._check_model_data(cases, warmup)
        self.warm_up(cases)
        # The time of the model fills of the timed input sets, without those of the warmup.
        self._fill_seconds.clear()
        self._compaction.waited_s, self._compaction.timed_again = 0.0, 0
        start = time.perf_counter()
        reference: Dict[str, List[Forward]] = {}
        probed: Dict[str, List[Forward]] = {}
        tokens: Dict[str, List[float]] = {}
        decode = [case for case in cases if case.is_decode]

        def replays(case: BreakdownCase, recording: Recording) -> Tuple[List[Forward], List[float]]:
            forwards: List[Forward] = []
            emitted: List[float] = []
            for sample in range(case.samples):
                timed, counts = self._replays(
                    case, recording, case.iterations or iterations, warmup, sample
                )
                forwards += timed
                emitted += counts
            return forwards, emitted

        with _without_gc():
            for case in decode:
                assert self._graph_recording is not None
                logger.info(f"E2E breakdown: {case.name}, unprobed graph replays")
                reference[case.name], tokens[case.name] = replays(case, self._graph_recording)
            for case in cases:
                if not case.is_decode:
                    logger.info(f"E2E breakdown: {case.name}, eager forwards")
                    reference[case.name], probed[case.name] = [], []
                    for sample in range(case.samples):
                        bracketed, timed = self._eager_forwards(
                            case, case.iterations or iterations, warmup, sample
                        )
                        reference[case.name] += bracketed
                        probed[case.name] += timed
                    self._check_segments(case, probed[case.name])
            if decode:
                logger.info("E2E breakdown: capturing the decode graphs with the probes")
                recording = self._capture_decode_graphs(bracket=False)
                for case in decode:
                    logger.info(f"E2E breakdown: {case.name}, probed graph replays")
                    probed[case.name], _ = replays(case, recording)
                    self._check_segments(case, probed[case.name])
                slower = _slower_references(decode, reference, probed)
                for _ in range(_REFERENCE_RETRIES):
                    if not slower:
                        break
                    logger.warning(
                        "E2E breakdown: the unprobed replays of "
                        f"{', '.join(case.name for case in slower)} took longer than their probed "
                        "replays; timing them again on graphs captured anew"
                    )
                    recording = self._capture_decode_graphs(bracket=True)
                    for case in slower:
                        logger.info(f"E2E breakdown: {case.name}, unprobed graph replays again")
                        again, again_tokens = replays(case, recording)
                        if _faster(again, reference[case.name]):
                            reference[case.name], tokens[case.name] = again, again_tokens
                    slower = _slower_references(slower, reference, probed)
                if slower:
                    logger.warning(
                        "E2E breakdown: the unprobed replays of "
                        f"{', '.join(case.name for case in slower)} still took longer than their "
                        f"probed replays after {_REFERENCE_RETRIES} more timings"
                    )
        logger.info(
            f"E2E breakdown: measured the cases in {time.perf_counter() - start:.1f} s; waited "
            f"{self._compaction.waited_s:.1f} s for memory compaction to stop, and timed input "
            f"sets {self._compaction.timed_again} more times because of it"
        )
        return {
            case.name: _case_result(
                case.samples,
                reference[case.name],
                probed[case.name],
                tokens.get(case.name),
                self._fill_seconds.get(case.name),
            )
            for case in cases
        }

    def warm_up(self, cases: Sequence[BreakdownCase]) -> None:
        """Compile and tune the kernels of the cases' forwards, and capture their decode graphs.

        The batch of each case runs one time eagerly, as in the startup warmup, with the autotuner
        in tuning mode. Here the autotuner profiles only the tuning buckets of the shapes that the
        forward reaches, not each bucket up to the token bound. Thus the timed forwards dispatch the
        tactics that a server tuned for their shapes. The batch is that of the first input set, with
        the cache fill of the case. Thus a model fill (``cache_fill: prefill``) runs and tunes its
        chunks before the engine captures the decode graphs, as the startup warmup runs the largest
        forwards first. The engine captures the decode graphs with only the start and end probes of
        the forward.

        The autotuner pass of the startup warmup also chooses the backends of MXFP8 GEMMs and tunes
        them. Thus a model with MXFP8 GEMMs runs that pass, and its cases then run without tuning.
        """
        start = time.perf_counter()
        executor, engine = self.executor, self.model_engine
        model = engine.model
        startup_autotune = any(
            isinstance(getattr(module, "quant_method", None), MXFP8LinearMethod)
            for module in model.modules()
        )
        tune = self.llm_args.enable_autotuner and not startup_autotune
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
            if startup_autotune:
                logger.info("E2E breakdown: the autotuner pass of the startup warmup (MXFP8 GEMMs)")
                self._run_startup_autotuner()
            elif tune:
                AutoTuner.get().setup_distributed_state(engine.mapping, executor.dist)
            with (
                self._graphs.no_cuda_graph(),
                autotune(tune_mode=tune, skip_dynamic_tuning_buckets=True),
            ):
                for case in cases:
                    logger.info(f"E2E breakdown: {case.name}, warmup forward")
                    try:
                        batch, _ = (self._decode_batch if case.is_decode else self._prefill_batch)(
                            case, 0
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

    def _run_startup_autotuner(self) -> None:
        """Run the autotuner pass of the startup warmup, in the mode that the startup warmup uses."""
        warmup = self._decoder._warmup
        mapping = self.model_engine.mapping
        helix = mapping.has_cp_helix()
        if (helix and warmup._config.is_disagg) or is_decode_only(warmup.sparse_attention_config):
            mode = AutotunerWarmupMode.GENERATION_ONLY
        elif helix:
            mode = AutotunerWarmupMode.CONTEXT_AND_FULL_GENERATION
        else:
            mode = AutotunerWarmupMode.CONTEXT_AND_SINGLE_GENERATION
        with warmup._torch_compile_bypass():
            warmup._run_autotuner_warmup(self.resource_manager, mode=mode)

    def _check_segments(self, case: BreakdownCase, forwards: List[Forward]) -> None:
        """Check that the probed forwards of ``case`` ran the segments of the ModelCore's spec.

        The check is ``instrument.check_forward``; it raises on every rank where a rank's forwards
        fail it. They all ran the first's segments (``_case_result``).
        """
        error: Optional[RuntimeError] = None
        try:
            check_forward(self.spec, self.module_layers, forwards[0])
        except RuntimeError as failure:
            error = RuntimeError(f"case {case.name}: {failure}")
        _raise_on_every_rank(error)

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
        recording: Recording,
        iterations: int,
        warmup: int,
        sample: int,
    ) -> Tuple[List[Forward], List[float]]:
        """Replay ``case``'s decode graph on input set ``sample``.

        The result is the segments and the tokens per step of each timed replay. The GPUs of the
        ranks start every replay together (``_HeldStart``, then ``_StartBarrier``). The tokens per
        step (``_tokens_per_step``) are those of one-engine speculative decoding, and none without
        it. If the replays repeat for memory compaction (``_Compaction``), they replay the tokens of
        the first timed replays again, with the warmup replays before them.
        """
        batch, fed_ids = self._decode_batch(case, sample)
        expected = (case.batch_size, 0, case.num_tokens(self.tokens_per_decode_step))
        # With the model's decode tokens, each warmup replay feeds the tokens it made to the next.
        # The input files replace these tokens.
        feeds = case.decode_inputs == MODEL_INPUTS and self._data.inputs is None

        def timing(first: bool) -> Tuple[Tuple[List[Forward], List[float]], Optional[int]]:
            nonlocal fed_ids
            check_inputs = first
            forwards: List[Forward] = []
            tokens: List[float] = []
            expired = 0
            compacted: Optional[int] = None
            for iteration in range(warmup + iterations):
                if iteration == warmup:
                    compacted = self._compaction.read()
                self._held_start.hold()
                try:
                    with torch.cuda.stream(self.executor.execution_stream):
                        recording.reset()
                        self._start_barrier()
                        outputs = self._forward(batch)
                    # Every rank has queued its replay.
                    mpi_barrier()
                finally:
                    expired += not self._held_start.release()
                replayed = recording.stamped()
                error: Optional[RuntimeError] = None
                emitted: Optional[float] = None
                try:
                    if len(replayed) != 1:
                        raise RuntimeError(
                            f"case {case.name}: {len(replayed)} captured forwards ran, not one "
                            "CUDA graph; a decode case replays the graph of its batch size"
                        )
                    self._check(case, replayed[0], expected, recording, fed_ids, check_inputs)
                    # Under attention DP each rank checks its own requests' tokens.
                    emitted = self._tokens_per_step(case, outputs)
                except RuntimeError as failure:
                    error = failure
                _raise_on_every_rank(error)
                check_inputs = first and feeds and iteration < warmup
                if check_inputs:
                    fed_ids = self._feed_model_tokens(
                        case, batch.generation_requests, outputs, sample, iteration == warmup - 1
                    )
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
            return (forwards, tokens), compacted

        try:
            return self._compaction.timed(f"{case.name}, input set {sample}, graph replays", timing)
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

    def _check_model_data(self, cases: Sequence[BreakdownCase], warmup: int) -> None:
        """Raise if this engine or the warmup cannot give the model data of a case.

        A model fill of a decode case writes the history of its requests. With SWA scratch reuse,
        the KV cache manager backs only the window of that history, as in a served decode step.
        Then the model's prefill has no pages to write. The model's decode tokens are the tokens
        that a one-engine speculative decoding step makes in its forward, in the warmup replays.
        The KV cache files replace the model fill, and the input files replace the model's decode
        tokens.
        """
        fills = [
            case.name
            for case in cases
            if case.is_decode
            and case.cache_fill == PREFILL_FILL
            and (case.kv_len > 0 or self._data.inputs is not None)
            and self._data.kv_cache is None
        ]
        if fills and getattr(self.kv_cache_manager, "enable_swa_scratch_reuse", False):
            raise ValueError(
                f"cases {fills}: the model's prefill cannot fill the caches of a decode case "
                f"(cache_fill: {PREFILL_FILL}). The KV cache manager reuses SWA scratch pages, so "
                "it backs only the window of a decode request's history"
            )
        made = [
            case.name
            for case in cases
            if case.decode_inputs == MODEL_INPUTS and self._data.inputs is None
        ]
        if made and not self._samples_in_forward:
            raise ValueError(
                f"cases {made}: the model's decode tokens (decode_inputs: {MODEL_INPUTS}) are the "
                "tokens that a one-engine speculative decoding step makes in its forward"
            )
        if made and warmup < 1:
            raise ValueError(
                f"cases {made}: the model's decode tokens (decode_inputs: {MODEL_INPUTS}) come "
                "from the warmup replays: run at least one (--warmup)"
            )

    def _feed_model_tokens(
        self,
        case: BreakdownCase,
        requests: Sequence[LlmRequest],
        outputs: Any,
        sample: int,
        last: bool,
    ) -> torch.Tensor:
        """Give ``requests`` the tokens that the step of ``outputs`` made, as their next inputs.

        The next inputs of a request are the last token that the step accepted and the drafts that
        the drafter made after it (``next_new_tokens``). The ranks of a tensor-parallel group run
        the same tokens: they feed the tokens of rank 0. The result is the ids that the requests
        feed. With ``last``, the tool logs the tokens of the first request.
        """
        rows: Optional[List[List[int]]] = None
        error: Optional[RuntimeError] = None
        try:
            rows = self._next_tokens(outputs, len(requests))
        except RuntimeError as failure:
            error = RuntimeError(f"case {case.name}: {failure}")
        _raise_on_every_rank(error)
        if not self._attention_dp:
            rows = _gather_ranks({"rows": rows})[0]["rows"]
        assert rows is not None
        fed: List[int] = []
        for request, row in zip(requests, rows):
            request.get_last_tokens = lambda beam=0, token=row[0]: token
            request.py_draft_tokens = row[1 : 1 + len(request.py_draft_tokens or [])]
            fed += [row[0], *request.py_draft_tokens]
        if last:
            logger.info(
                f"E2E breakdown: {case.name}, input set {sample}: the timed replays run the "
                f"model's decode tokens, {len(set(fed))} distinct of {len(fed)}; request 0: "
                f"{fed[: self.tokens_per_decode_step]}"
            )
        return torch.tensor(fed, dtype=torch.int32)

    def _next_tokens(self, outputs: Any, size: int) -> List[List[int]]:
        """The next input tokens of the ``size`` requests of a step: each request's row of ids.

        A row is the last token that the step accepted, then the drafts after it. They are the
        ``next_new_tokens`` of the step, or else its ``new_tokens`` and ``next_draft_tokens``.
        """
        width = self.tokens_per_decode_step
        get = outputs.get if isinstance(outputs, Mapping) else (lambda key: None)
        if get("next_new_tokens") is not None:
            rows = get("next_new_tokens")[:size, :width]
        elif all(
            get(key) is not None for key in ("new_tokens", "new_tokens_lens", "next_draft_tokens")
        ):
            lens = get("new_tokens_lens")[:size].long().clamp(min=1)
            accepted = get("new_tokens")[:size].gather(1, (lens - 1).unsqueeze(1))
            rows = torch.cat([accepted, get("next_draft_tokens")[:size, : width - 1]], dim=1)
        else:
            raise RuntimeError(
                "the forward returned neither next_new_tokens nor new_tokens and "
                "next_draft_tokens, the tokens that the step made"
            )
        rows = rows.to("cpu", torch.int64)
        if tuple(rows.shape) != (size, width):
            raise RuntimeError(
                f"the step made next tokens of the shape {tuple(rows.shape)}, not ({size}, {width})"
            )
        if size and (int(rows.min()) < 0 or int(rows.max()) >= self._vocab_size):
            raise RuntimeError(
                f"the step made next tokens outside the vocabulary of {self._vocab_size} ids"
            )
        return rows.tolist()

    def _eager_forwards(
        self, case: BreakdownCase, iterations: int, warmup: int, sample: int
    ) -> Tuple[List[Forward], List[Forward]]:
        """Run ``case``'s prefill chunk of input set ``sample`` eagerly, in the two probe modes.

        The batch runs with the bracket probes, then with all the probes. The result is the
        segments of each timed forward of the two modes.
        """
        batch, fed_ids = self._prefill_batch(case, sample)
        try:
            bracketed = self._timed_forwards(case, sample, batch, fed_ids, True, iterations, warmup)
            return bracketed, self._timed_forwards(
                case, sample, batch, fed_ids, False, iterations, warmup
            )
        finally:
            self.release_batch()

    def _timed_forwards(
        self,
        case: BreakdownCase,
        sample: int,
        batch: ScheduledRequests,
        fed_ids: torch.Tensor,
        bracket: bool,
        iterations: int,
        warmup: int,
    ) -> List[Forward]:
        """Run the prefill ``batch`` of ``case`` eagerly; the segments of each timed forward.

        The timed forwards must not make the caching allocator release memory or retry. If they
        repeat for memory compaction (``_Compaction``), the warmup forwards run before them again.
        """
        # The chunks of the input files can differ from the input_len of the case.
        expected = (case.batch_size, case.batch_size, fed_ids.numel())

        def timing(first: bool) -> Tuple[List[Forward], Optional[int]]:
            forwards = []
            releases: Mapping[str, int] = {}
            compacted: Optional[int] = None
            for iteration in range(warmup + iterations):
                if iteration == warmup:
                    releases = allocator_releases()
                    compacted = self._compaction.read()
                # On the forward's stream, which then clears the timestamp slots before its probes.
                with (
                    torch.cuda.stream(self.executor.execution_stream),
                    instrument(
                        self.model_engine.model,
                        self.spec,
                        captured=False,
                        bracket=bracket,
                        module_layers=self.module_layers,
                        start_barrier=self._start_barrier,
                    ) as recording,
                ):
                    # Aligned once the calls are wrapped, so that no rank starts its forward late.
                    _align_ranks()
                    self._forward(batch)
                ran = recording.forwards()
                error: Optional[RuntimeError] = None
                try:
                    if len(ran) != 1:
                        raise RuntimeError(
                            f"case {case.name}: {len(ran)} eager forwards recorded, not one; a "
                            "prefill case runs without CUDA graphs"
                        )
                    self._check(
                        case, ran[0], expected, recording, fed_ids, first and iteration == 0
                    )
                except RuntimeError as failure:
                    error = failure
                _raise_on_every_rank(error)
                if iteration >= warmup:
                    forwards.append(recording.segments(ran[0]))
            check_no_allocator_release(case.name, releases)
            return forwards, compacted

        probes = "bracket" if bracket else "module"
        return self._compaction.timed(
            f"{case.name}, input set {sample}, eager forwards with the {probes} probes", timing
        )

    def _check(
        self,
        case: BreakdownCase,
        forward: RecordedForward,
        expected_shape: Tuple[int, int, int],
        recording: Recording,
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
            # Without greedy graphs, greedy requests take the sampled path, as in serving.
            spec_metadata = self._decoder.spec_metadata
            greedy = spec_metadata.is_all_greedy_sample
            expected = case.decodes_greedily and spec_metadata.greedy_graphs
            if greedy != expected:
                raise RuntimeError(
                    f"case {case.name}: the forward took the "
                    + ("greedy" if greedy else "sampled")
                    + " path, not the "
                    + ("greedy" if expected else "sampled")
                    + " path of the case's requests"
                    + (f" ({dict(case.sampling)})" if case.sampling else "")
                )
        if not check_inputs:
            return
        input_ids = recording.input_ids(forward)
        if input_ids is None:
            if not self._unchecked_input_ids:
                logger.warning(
                    "E2E breakdown: the ModelCore's forward ran without input_ids, so the tool "
                    "cannot check that the forwards ran the seeded token ids"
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

    def _random_ids(
        self,
        rows: int,
        columns: int,
        sample: int,
        *,
        prompt: bool = False,
        consecutive: bool = False,
    ) -> torch.Tensor:
        """Seeded random token ids of input set ``sample``.

        They are the ids of a forward, or with ``prompt`` the ids of the prompts of a decode case.
        With ``consecutive``, each row counts up by one from a seeded random id, modulo the
        vocabulary (``prompt_ids: consecutive``).
        """
        # The ranks of a tensor-parallel group draw the same ids: they run the same tokens.
        seed = self._ids_seed + sample * _SET_SEED_STEP + (_PROMPT_SEED_OFFSET if prompt else 0)
        generator = torch.Generator().manual_seed(seed)
        if consecutive:
            starts = torch.randint(0, self._vocab_size, (rows, 1), generator=generator)
            return ((starts + torch.arange(columns)) % self._vocab_size).to(torch.int32)
        return torch.randint(
            0, self._vocab_size, (rows, columns), dtype=torch.int32, generator=generator
        )

    def _read_data(
        self, case: BreakdownCase, sample: int
    ) -> Tuple[Optional[Inputs], Optional[Dict[str, Any]], List[int]]:
        """This rank's data files of input set ``sample`` of ``case``, and the cached tokens of its requests.

        The files are the input file and the KV cache file, or None where the tool makes the data.
        Each request has the cached tokens of the files, or else the ``kv_len`` of the case. This is
        a collective that every rank calls. A file that fails its checks raises on every rank.
        Without attention DP, the input files of the ranks must hold the same requests.
        """
        size = case.batch_size
        past = [case.kv_len] * size
        if self._data.inputs is None and self._data.kv_cache is None:
            return None, None, past
        rank = global_mpi_rank()
        inputs: Optional[Inputs] = None
        kv_cache: Optional[Dict[str, Any]] = None
        error: Optional[RuntimeError] = None
        try:
            path = self._data.inputs_path(case.name, sample, rank)
            if path is not None:
                inputs = read_inputs(
                    path,
                    batch_size=size,
                    vocab_size=self._vocab_size,
                    tokens_per_request=self.tokens_per_decode_step if case.is_decode else None,
                )
                past = inputs.past_lens
            path = self._data.kv_cache_path(case.name, sample, rank)
            if path is not None:
                kv_cache = read_kv_cache(path, batch_size=size)
                cached = [int(length) for length in kv_cache["past_lens"].tolist()]
                if inputs is not None and cached != past:
                    raise ValueError(
                        f"{path}: past_lens {cached} are not the past_lens {past} of {inputs.path}"
                    )
                past = cached
            self._check_lengths(case, past, inputs)
        except READ_ERRORS as failure:
            error = RuntimeError(f"case {case.name}, input set {sample}: {failure}")
        _raise_on_every_rank(error)
        if inputs is not None and not self._attention_dp:
            digest = [
                inputs.past_lens,
                inputs.input_lens,
                zlib.crc32(inputs.input_ids.numpy().tobytes()),
            ]
            gathered = [value["inputs"] for value in _gather_ranks({"inputs": digest})]
            differ = [other for other, value in enumerate(gathered) if value != gathered[0]]
            if differ:
                raise RuntimeError(
                    f"case {case.name}, input set {sample}: the input files of ranks {differ} hold "
                    "other lengths or token ids than the input file of rank 0, and the ranks of a "
                    "tensor-parallel group run one batch"
                )
        logger.info(
            f"E2E breakdown: {case.name}, input set {sample}: {size} requests of "
            f"{min(past)}..{max(past)} cached tokens"
            + ("" if inputs is None else f" and {sum(inputs.input_lens)} input tokens")
            + " from the data files"
        )
        return inputs, kv_cache, past

    def _check_lengths(
        self, case: BreakdownCase, past: Sequence[int], inputs: Optional[Inputs]
    ) -> None:
        """Raise if the lengths of the data files of ``case`` do not fit the engine or the cache fill.

        The serving configuration and the cases set the engine limits (``cases.engine_llm_args``).
        A model fill (``cache_fill: prefill``) writes the same number of cached tokens for each
        request.
        """
        size = case.batch_size
        chunks = [case.input_len] * size if inputs is None else inputs.input_lens
        # A decode request runs one step of tokens_per_decode_step tokens on its input token.
        new = [case.input_len] * size if case.is_decode else chunks
        longest = max(p + n for p, n in zip(past, new)) + self.tokens_per_decode_step
        if longest > self._config.max_seq_len:
            raise ValueError(
                f"the data files give requests of up to {longest} tokens, and the engine has a "
                f"max_seq_len of {self._config.max_seq_len}: raise the kv_len of the case"
            )
        tokens = size * self.tokens_per_decode_step if case.is_decode else sum(chunks)
        if tokens > self._config.max_num_tokens:
            raise ValueError(
                f"the data files give a forward of {tokens} tokens, and the engine has a "
                f"max_num_tokens of {self._config.max_num_tokens}: raise the input_len of the case"
            )
        if case.cache_fill == PREFILL_FILL and self._data.kv_cache is None and len(set(past)) > 1:
            raise ValueError(
                f"the model fill (cache_fill: {PREFILL_FILL}) writes one number of cached tokens "
                f"for each request, and the data files give {sorted(set(past))}"
            )

    def _decode_batch(
        self, case: BreakdownCase, sample: int
    ) -> Tuple[ScheduledRequests, torch.Tensor]:
        """``case``'s generation requests of input set ``sample``, and the token ids they feed.

        The requests are built as the decoder's CUDA graph warmup builds them. Each has the cached
        tokens of the data files, or else ``kv_len`` cached tokens. Then the tool fills the caches
        of these tokens (``_fill_caches``). The token ids are those of the input file, or else
        seeded random ids.
        """
        factory, config, rm = self._factory, self._config, self.resource_manager
        size = case.batch_size
        inputs, kv_cache, past = self._read_data(case, sample)
        add_kwargs = {}
        # With SWA scratch reuse, the manager cannot add the draft tokens to a materialized
        # history. The requests then declare their history, as the decoder's CUDA graph warmup
        # does, and a sliding-window pool keeps only the window of each request.
        add_parameters = inspect.signature(self.kv_cache_manager.add_dummy_requests).parameters
        scratch_reuse = getattr(self.kv_cache_manager, "enable_swa_scratch_reuse", False)
        if "materialize_history" in add_parameters and not scratch_reuse:
            add_kwargs["materialize_history"] = True
        # The history is cached; the request's one input token comes on top of it.
        requests = self.kv_cache_manager.add_dummy_requests(
            list(range(size)),
            token_nums=[length + 1 for length in past],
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
                f"case {case.name}: no KV cache for {size} requests of up to {max(past)} cached "
                "tokens; raise kv_cache_config"
            )
        batch = ScheduledRequests()
        batch.generation_requests = requests
        batch = factory.finish_cuda_graph_warmup_request(batch, rm, size, self.draft_len)
        if batch is None:
            raise RuntimeError(f"case {case.name}: the dummy requests' other resources do not fit")
        batch = self._batch_stack.enter_context(factory.release_batch_context(batch, rm))
        # A model fill runs the requests as context requests: the decode fields come after it.
        self._fill_caches(case, sample, batch.generation_requests, past, kv_cache)
        # The engine reads a generation request's input from its last token and draft tokens.
        if inputs is not None:
            rows = inputs.rows()
        else:
            rows = self._random_ids(size, self.tokens_per_decode_step, sample).tolist()
        fed = []
        for request, row in zip(batch.generation_requests, rows):
            request.get_last_tokens = lambda beam=0, token=row[0]: token
            request.py_draft_tokens = row[1 : 1 + len(request.py_draft_tokens or [])]
            # A served decode step verifies the drafts that the drafter made in the step before.
            # The engine forces the acceptance only of a request with such drafts.
            request.py_real_draft_len = self.draft_len
            fed += [row[0], *request.py_draft_tokens]
        return batch, torch.tensor(fed, dtype=torch.int32)

    def _prefill_batch(
        self, case: BreakdownCase, sample: int
    ) -> Tuple[ScheduledRequests, torch.Tensor]:
        """``case``'s context requests of input set ``sample``, and the token ids they feed.

        The requests are built as the engine's general warmup builds them. Each computes the chunk
        of its prompt after its cached tokens: ``input_len`` tokens after ``kv_len`` cached tokens,
        or the chunk and the cached tokens of the data files. Then the tool fills the caches of the
        cached tokens (``_fill_caches``). The prompts hold seeded ids, with the chunks of the input
        file in place of their chunks.
        """
        config, rm = self._config, self.resource_manager
        size = case.batch_size
        inputs, kv_cache, past = self._read_data(case, sample)
        chunks = [case.input_len] * size if inputs is None else inputs.input_lens
        prompt_lens = [cached + chunk for cached, chunk in zip(past, chunks)]
        requests = self.kv_cache_manager.add_dummy_requests(
            list(range(size)),
            token_nums=prompt_lens,
            is_gen=False,
            max_num_draft_tokens=config.max_total_draft_tokens,
            kv_reserve_draft_tokens=config.max_draft_loop_tokens,
            use_mrope=config.use_mrope,
            draft_kv_cache_manager=get_draft_kv_cache_manager(config.spec_config, rm),
            capture_sampling_params=_sampling_params(case),
        )
        if requests is None:
            raise RuntimeError(
                f"case {case.name}: no KV cache for {size} requests of up to {max(prompt_lens)} "
                "tokens; raise kv_cache_config"
            )
        # The engine reads a context chunk's input from the request's prompt tokens, and the token
        # after a chunk that is not the last.
        prompts = self._random_ids(
            size, max(prompt_lens), sample, consecutive=case.prompt_ids == CONSECUTIVE_IDS
        ).tolist()
        chunk_ids = None if inputs is None else inputs.rows()
        fed: List[int] = []
        for i, request in enumerate(requests):
            row = prompts[i][: prompt_lens[i]]
            if chunk_ids is not None:
                row = row[: past[i]] + chunk_ids[i]
            fed += row[past[i] :]
            request.context_current_position = past[i]
            request.context_chunk_size = chunks[i]
            request.get_tokens_range = lambda beam, begin, end, tokens=row: tokens[begin:end]
            request.get_token = lambda beam, position, tokens=row: tokens[position]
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
        self._fill_caches(case, sample, requests, past, kv_cache)
        return batch, torch.tensor(fed, dtype=torch.int32)

    def _fill_caches(
        self,
        case: BreakdownCase,
        sample: int,
        requests: Sequence[LlmRequest],
        past: Sequence[int],
        kv_cache: Optional[Dict[str, Any]],
    ) -> None:
        """Fill the caches of input set ``sample`` as ``case.cache_fill`` sets, then the draft counts.

        ``past`` holds the cached tokens of each request. With ``random``, the pools hold seeded
        random bytes, and the index keys are seeded keys as the indexer writes them
        (``_IndexKeys``). With ``zeros``, the pools and the index keys hold zeros. With
        ``prefill``, they hold zeros, and then the model writes the caches of the cached tokens of
        ``requests`` (``_model_fill``). Thus the caches that no prefill writes, such as the cached
        draft updates of a recurrent layer, hold zeros, not random bytes. A decode case prefills
        seeded random prompts. A prefill case prefills the start of the prompts of its requests.
        The accepted-draft counts of the recurrent state slots are those of the forced acceptance
        (``_AcceptedDrafts``). The KV cache file ``kv_cache`` replaces this fill and these counts
        (``_restore_caches``). The fills run on the stream of the forwards that read the caches.
        That stream first waits for the stream of the caller, where the requests of the batch set
        up their resources.
        """
        seed = self.seed + sample * _SET_SEED_STEP
        stream = self.executor.execution_stream
        stream.wait_stream(torch.cuda.current_stream())
        if kv_cache is not None:
            self._restore_caches(case, sample, requests, kv_cache)
            return
        with torch.cuda.stream(stream):
            if case.cache_fill == "random":
                fill_random_(self._cache_regions, seed)
                self._index_keys.fill_(seed)
            else:
                for region in self._cache_regions:
                    region.zero_()
                for pages in self._index_keys.pages:
                    pages.zero_()
        # ``_check_lengths`` checked that a model fill has one length for each request.
        length = past[0]
        if case.cache_fill == PREFILL_FILL and length > 0:
            prompts = None
            if case.is_decode:
                prompts = self._random_ids(
                    len(requests),
                    length,
                    sample,
                    prompt=True,
                    consecutive=case.prompt_ids == CONSECUTIVE_IDS,
                ).tolist()
            start = time.perf_counter()
            forwards = self._model_fill(requests, length, prompts)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            self._fill_seconds[case.name] += seconds
            logger.info(
                f"E2E breakdown: {case.name}, input set {sample}: the model wrote the caches of "
                f"{len(requests)} x {length} tokens in {forwards} forwards, {seconds:.1f} s"
            )
        with torch.cuda.stream(stream):
            self._accepted_drafts.fill_(seed, self.forced_acceptance, self.draft_len)

    def _restore_caches(
        self,
        case: BreakdownCase,
        sample: int,
        requests: Sequence[LlmRequest],
        kv_cache: Dict[str, Any],
    ) -> None:
        """Set the caches to zero, then write the KV cache file of input set ``sample`` into them.

        Request ``i`` of the file goes to ``requests[i]`` (``data_files.restore_kv_cache``). The
        writes run on the stream of the forwards. This is a collective that every rank calls: a
        file that fails its checks raises on every rank.
        """
        path = self._data.kv_cache_path(case.name, sample, global_mpi_rank())
        assert path is not None
        stream = self.executor.execution_stream
        start = time.perf_counter()
        counts: Dict[str, int] = {}
        error: Optional[RuntimeError] = None
        with torch.cuda.stream(stream):
            # The regions of a KVCacheManagerV2 are all its GPU pools, with the index keys and the
            # recurrent states.
            for region in self._cache_regions:
                region.zero_()
            try:
                counts = restore_kv_cache(
                    kv_cache,
                    path,
                    self.kv_cache_manager,
                    [request.py_request_id for request in requests],
                )
            except (*READ_ERRORS, IndexError) as failure:
                error = RuntimeError(f"case {case.name}, input set {sample}: {failure}")
        stream.synchronize()
        _raise_on_every_rank(error)
        (logger.warning if counts["missing"] else logger.info)(
            f"E2E breakdown: {case.name}, input set {sample}: wrote {counts['pages']} pages and "
            f"{counts['slots']} slots of {path} in {time.perf_counter() - start:.1f} s; "
            f"{counts['missing']} pages of the file have no page in the requests, and "
            f"{counts['extra']} pages of the requests have no page in the file and hold zeros"
        )

    def _model_fill(
        self,
        requests: Sequence[LlmRequest],
        length: int,
        prompts: Optional[List[List[int]]] = None,
    ) -> int:
        """Write the caches of the first ``length`` tokens of ``requests`` with the model's prefill.

        The requests run as context requests over the tokens ``[0, length)`` of their prompts. The
        prompts are ``prompts``, or without them the prompts that the requests read. The forwards
        are those of a serving scheduler with chunked prefill and the engine's ``max_num_tokens``. A
        forward runs the whole prompts of as many requests as fit. A longer prompt runs in chunks
        of one request, and each chunk but the last ends on a page of the KV cache. Every rank runs
        the same forwards, which the collectives of the model need. Then each request gets back its
        state, its draft tokens and its context chunk. The result is the number of forwards.
        """
        block = self._tokens_per_block
        budget = int(self._config.max_num_tokens)
        chunk = max(block, budget // block * block)
        plan: List[Tuple[List[LlmRequest], int, int]] = []
        if length <= chunk:
            per_forward = max(1, budget // length)
            for first in range(0, len(requests), per_forward):
                plan.append((list(requests[first : first + per_forward]), 0, length))
        else:
            for request in requests:
                for begin in range(0, length, chunk):
                    plan.append(([request], begin, min(begin + chunk, length)))
        # A context request's chunk size is readable; a generation request's is not.
        saved = [
            (
                request.state,
                request.py_draft_tokens,
                request.context_current_position,
                request.context_chunk_size
                if request.state == LlmRequestState.CONTEXT_INIT
                else None,
            )
            for request in requests
        ]
        try:
            if prompts is not None:
                for request, prompt in zip(requests, prompts):
                    request.get_tokens_range = lambda beam, begin, end, tokens=prompt: tokens[
                        begin:end
                    ]
                    request.get_token = lambda beam, position, tokens=prompt: tokens[position]
            for members, begin, end in plan:
                for request in members:
                    request.state = LlmRequestState.CONTEXT_INIT
                    request.py_draft_tokens = []
                    request.context_current_position = begin
                    request.context_chunk_size = end - begin
                batch = ScheduledRequests()
                batch.reset_context_requests(members)
                self._forward(batch)
        finally:
            for request, (state, drafts, position, chunk_size) in zip(requests, saved):
                request.state = state
                request.py_draft_tokens = drafts
                request.context_current_position = position
                if chunk_size is not None:
                    request.context_chunk_size = chunk_size
                if prompts is not None:
                    del request.get_tokens_range, request.get_token
        return len(plan)

    def _capture_decode_graphs(self, *, bracket: bool) -> Recording:
        """Capture the decode cases' CUDA graphs in place of any captured before.

        With ``bracket``, the graphs fire only the start and end probes of the forward. Else they
        fire the probes of each layer and the module probes of ``module_layers``. The graph warmup
        builds its requests in an empty KV cache. Thus the function first frees the padding requests
        of the CUDA graphs and then allocates them again. A release of the graphs only forgets these
        requests.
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
            instrument(
                self.model_engine.model,
                self.spec,
                captured=True,
                bracket=bracket,
                module_layers=self.module_layers,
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
    samples: int,
    reference: List[Forward],
    probed: List[Forward],
    tokens_per_step: Optional[List[float]] = None,
    cache_fill_s: Optional[float] = None,
) -> Dict[str, Any]:
    layout = [(segment.name, segment.layer) for segment in probed[0]]
    for forward in probed[1:]:
        if [(segment.name, segment.layer) for segment in forward] != layout:
            raise RuntimeError("the probed forwards of a case fired different probes")
    result: Dict[str, Any] = {
        "samples": samples,
        "forward_ms": [sum(segment.ms for segment in forward) for forward in reference],
        "probed_forward_ms": [sum(segment.ms for segment in forward) for forward in probed],
        "segments": [
            {"name": name, "layer": layer, "ms": [forward[i].ms for forward in probed]}
            for i, (name, layer) in enumerate(layout)
        ],
    }
    if tokens_per_step:
        result["tokens_per_step"] = tokens_per_step
    if cache_fill_s is not None:
        result["cache_fill_s"] = cache_fill_s
    return result
