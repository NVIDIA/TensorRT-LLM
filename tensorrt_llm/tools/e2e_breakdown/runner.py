# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the engine of a serving configuration on every rank and time the forwards of the cases.

Each rank builds its executor with ``create_py_executor``, as a serving worker does, from the
serving configuration with the settings of ``cases.engine_llm_args`` and no KV cache estimation.
The build runs under a bracket recording, so the decode CUDA graphs its warmup captures fire only
the forward's start and end probes: their replays give each decode case's reference time.
Prefill cases run eagerly, once with a bracket recording and once with every probe. Then the
decode graphs are released and captured again with every probe, and their replays give the
decode cases' breakdowns.

Every case starts from the same cache contents (seeded random bytes in every cache pool) and
feeds the same seeded random token ids on every rank, so that data-dependent kernels (MoE
routing, sparse attention selection) see varied inputs, and the tool checks that each forward ran
those ids. A DFlash2 drafter maps every dummy request to its dummy slot, whose history is zero:
the drafter part of a step is cheaper than in serving.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2 import breakdown
from tensorrt_llm._torch.pyexecutor.hang_detector import distributed_warmup_guard
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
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
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import cache_regions, fill_random_

from .cases import BreakdownCase, engine_llm_args

#: One iteration of a case: its segments in forward order.
Forward = List[breakdown.Segment]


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

    spec_config = llm_args(config).speculative_config
    tokens_per_decode_step = 1 if spec_config is None else spec_config.tokens_per_gen_step
    args = llm_args(
        engine_llm_args(
            config, cases, tokens_per_decode_step=tokens_per_decode_step, load_format=load_format
        )
    )
    mapping = args.parallel_config.to_mapping()
    if mapping.enable_attention_dp or mapping.pp_size > 1 or mapping.cp_size > 1:
        raise NotImplementedError(
            "the E2E breakdown runs one batch on every rank of a tensor- and expert-parallel "
            "engine: attention DP, pipeline and context parallelism are not supported"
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
) -> List[Dict[str, Any]]:
    """Measure ``cases`` on every rank of the engine ``config`` builds; one result per rank.

    The ranks are those of the launcher a serving LLM would use: the external MPI processes of
    ``trtllm-llmapi-launch``, or MPI workers spawned on this node; a single-rank engine runs in
    this process. ``log_level`` applies to this process and to rank 0; the other ranks keep theirs.
    """
    _set_log_level(log_level)
    llm_args = build_llm_args(model, config, cases, load_format=load_format)
    spec = RankSpec(model, llm_args, tuple(cases), iterations, warmup, seed, log_level)
    world_size = llm_args.parallel_config.world_size
    if get_spawn_proxy_process_env():
        session = create_mpi_comm_session(world_size)
    elif world_size > 1:
        session = MpiPoolSession(n_workers=world_size)
    else:
        return [run_rank(spec)]
    try:
        return session.submit_sync(run_rank, spec)
    finally:
        session.shutdown()


def run_rank(spec: RankSpec) -> Dict[str, Any]:
    """This rank's part of a breakdown: build the engine, measure every case, shut the engine down.

    Every rank of the session runs it at once.
    """
    with _rank_environment(spec.llm_args, spec.log_level):
        runner = BreakdownRunner(spec.model, spec.llm_args, seed=spec.seed)
        try:
            cases = runner.measure(spec.cases, iterations=spec.iterations, warmup=spec.warmup)
            return {
                "rank": global_mpi_rank(),
                "tokens_per_decode_step": runner.tokens_per_decode_step,
                "layer_kinds": runner.layer_kinds(),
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


def _vocab_size(model: torch.nn.Module) -> int:
    config = model.model_config.pretrained_config
    for candidate in (config, getattr(config, "text_config", None)):
        size = getattr(candidate, "vocab_size", None)
        if size:
            return int(size)
    raise ValueError("the model's config has no vocab_size")


class BreakdownRunner:
    """This rank's engine, built as a serving worker builds it, and the cases' timed forwards."""

    def __init__(self, model: str, llm_args: TorchLlmArgs, *, seed: int) -> None:
        self.seed = seed
        executor = None
        graph_recording = None
        try:
            with contextlib.ExitStack() as stack:
                if llm_args.cuda_graph_config is not None:
                    graph_recording = stack.enter_context(
                        breakdown.recording(captured=True, bracket=True)
                    )
                executor = create_py_executor(llm_args, checkpoint_dir=model, start_worker=False)
            if not isinstance(executor, PyExecutor):
                raise TypeError(
                    f"{model} builds a {type(executor).__name__}; the E2E breakdown times a "
                    "generation model's forwards"
                )
        except BaseException:
            # A built executor holds GPU memory and communicators; release them before raising.
            if executor is not None:
                executor.shutdown()
            raise
        self.executor = executor
        # The decode graphs replay into this recording's timestamp slots; it outlives them.
        self._graph_recording: Optional[breakdown.Recording] = graph_recording
        assert executor.model_engine is not None and executor.resource_manager is not None
        self.model_engine = executor.model_engine
        self.resource_manager = executor.resource_manager
        self.kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        runner: Any = self.model_engine._runner
        self._factory = runner._dummy_requests
        self._graphs = runner._graphs
        self._config = self._factory._config
        self.draft_len = get_static_draft_len(self._config.spec_config)
        self.tokens_per_decode_step = self._factory.get_runtime_tokens_per_gen_step(self.draft_len)
        self._vocab_size = _vocab_size(self.model_engine.model)
        self._cache_regions = cache_regions(self.kv_cache_manager)
        self._batch_stack = contextlib.ExitStack()
        self._unchecked_input_ids = False
        logger.info(
            f"E2E breakdown: {len(self._cache_regions)} cache pools, "
            f"{sum(r.numel() for r in self._cache_regions) / (1 << 30):.2f} GiB, seeded random fill"
        )

    def layer_kinds(self) -> Dict[int, str]:
        """The ModelCore's ``breakdown_layer_kinds()``, or no kinds."""
        kinds = getattr(self.model_engine.model, "breakdown_layer_kinds", None)
        return {} if kinds is None else {int(k): str(v) for k, v in kinds().items()}

    def measure(
        self, cases: Sequence[BreakdownCase], *, iterations: int, warmup: int
    ) -> Dict[str, Dict[str, Any]]:
        """Every case's reference and probed forwards, one value per timed iteration.

        The result is ``{case: {"forward_ms": [...], "probed_forward_ms": [...], "segments":
        [{"name", "layer", "ms": [...]}]}}``.
        """
        reference: Dict[str, List[Forward]] = {}
        probed: Dict[str, List[Forward]] = {}
        decode = [case for case in cases if case.is_decode]
        for case in decode:
            assert self._graph_recording is not None
            logger.info(f"E2E breakdown: {case.name}, unprobed graph replays")
            reference[case.name] = self._replays(
                case, self._graph_recording, case.iterations or iterations, warmup
            )
        for case in cases:
            if not case.is_decode:
                logger.info(f"E2E breakdown: {case.name}, eager forwards")
                count = case.iterations or iterations
                reference[case.name] = self._eager_forwards(case, True, count, warmup)
                probed[case.name] = self._eager_forwards(case, False, count, warmup)
        if decode:
            logger.info("E2E breakdown: capturing the decode graphs with every probe")
            recording = self._recapture()
            for case in decode:
                logger.info(f"E2E breakdown: {case.name}, probed graph replays")
                probed[case.name] = self._replays(
                    case, recording, case.iterations or iterations, warmup
                )
        return {case.name: _case_result(reference[case.name], probed[case.name]) for case in cases}

    def _forward(self, batch: ScheduledRequests) -> None:
        with torch.cuda.stream(self.executor.execution_stream), torch.inference_mode():
            self.model_engine.forward(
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
    ) -> List[Forward]:
        """Replay ``case``'s decode graph; the segments of each timed replay."""
        batch, fed_ids = self._decode_batch(case)
        expected = (case.batch_size, 0, case.num_tokens(self.tokens_per_decode_step))
        try:
            forwards = []
            for iteration in range(warmup + iterations):
                with torch.cuda.stream(self.executor.execution_stream):
                    recording.reset()
                    self._forward(batch)
                replayed = recording.stamped()
                if len(replayed) != 1:
                    raise RuntimeError(
                        f"case {case.name}: {len(replayed)} captured forwards ran, not one CUDA "
                        "graph; a decode case replays the graph of its batch size"
                    )
                self._check(case, replayed[0], expected, recording, fed_ids, iteration == 0)
                if iteration >= warmup:
                    forwards.append(recording.segments(replayed[0]))
            return forwards
        finally:
            self.release_batch()

    def _eager_forwards(
        self, case: BreakdownCase, bracket: bool, iterations: int, warmup: int
    ) -> List[Forward]:
        """Run ``case``'s prefill chunk eagerly; the segments of each timed forward."""
        batch, fed_ids = self._prefill_batch(case)
        expected = (
            case.batch_size,
            case.batch_size,
            case.num_tokens(self.tokens_per_decode_step),
        )
        try:
            forwards = []
            for iteration in range(warmup + iterations):
                # On the forward's stream, which then clears the timestamp slots before its probes.
                with (
                    torch.cuda.stream(self.executor.execution_stream),
                    breakdown.recording(captured=False, bracket=bracket) as recording,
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
        """The forward ran the case's batch, and (``check_inputs``) the token ids fed to it."""
        if forward.shape != expected_shape:
            raise RuntimeError(
                f"case {case.name}: the forward ran (requests, context requests, tokens) "
                f"{forward.shape}, not {expected_shape}"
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
        # Every rank draws the same ids: tensor-parallel ranks run the same tokens.
        generator = torch.Generator().manual_seed(self.seed)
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
        fill_random_(self._cache_regions, self.seed)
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
        fill_random_(self._cache_regions, self.seed)
        return batch, ids[:, case.kv_len :].reshape(-1)

    def _recapture(self) -> breakdown.Recording:
        """Capture the decode graphs again, with every probe, in place of the build's.

        Graph warmup builds its requests in an empty KV cache, so the CUDA graph padding requests
        that the build allocated after its capture are freed first (releasing the graphs would
        only forget them) and allocated again afterwards.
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
            breakdown.recording(captured=True) as recording,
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


def _case_result(reference: List[Forward], probed: List[Forward]) -> Dict[str, Any]:
    layout = [(segment.name, segment.layer) for segment in probed[0]]
    for forward in probed[1:]:
        if [(segment.name, segment.layer) for segment in forward] != layout:
            raise RuntimeError("the probed forwards of a case fired different probes")
    return {
        "forward_ms": [sum(segment.ms for segment in forward) for forward in reference],
        "probed_forward_ms": [sum(segment.ms for segment in forward) for forward in probed],
        "segments": [
            {"name": name, "layer": layer, "ms": [forward[i].ms for forward in probed]}
            for i, (name, layer) in enumerate(layout)
        ],
    }
