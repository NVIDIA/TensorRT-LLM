# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU LLM API tests on the PyTorch backend.

Tests that can run on one LLM share it through a class-scoped ``llm``
fixture: each class builds its LLM once and shuts it down before the next
test outside the class runs. The TP2 NIXL KV sleep test runs a context engine
and a generation engine together to exercise the KV transfer.

The tests are ordered so that consecutive LLMs of the same size reuse the
MPI pool that the session-reuse plugin caches
(tests/test_common/session_reuse.py): the tests whose LLMs cannot reuse it
(TP1, PP4, RPC) come last.
"""

import asyncio
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Dict

import pytest
import torch
from utils.util import skip_ray

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import RequestOutput
from tensorrt_llm.llmapi.engine_client.rpc_proxy import \
    GenerationExecutorRpcProxy
from tensorrt_llm.sampling_params import SamplingParams

from .llm_logprobs_test_utils import (check_llm_return_logprobs,
                                      return_logprobs_llm_kwargs)
from .llm_stats_test_utils import (llm_get_stats_async_test_harness,
                                   llm_get_stats_test_harness)
from .llm_test_utils import (check_logits_processor, global_kvcache_config,
                             tinyllama_logits_processor_test_harness)
from .model_paths import get_model_path, llama_model_path


@contextmanager
def _shared_llm(**llm_kwargs) -> Iterator[LLM]:
    """Build an LLM for the tests of a class to share.

    The LLM serves one request before the tests start. The MPI proxy starts
    its result-dispatch thread on the first request, and the thread-leak
    check covers only the test call, so that thread must already exist when
    the first test starts.

    The warm-up request comes from outside any event loop, so the LLM cannot
    serve ``get_stats_async`` or ``get_kv_cache_events_async``: their results
    get an async queue only when the first request comes from a running loop.

    If one of the class's tests fails, the session-reuse plugin retires the
    LLM's MPI pool when the LLM returns it, instead of caching it
    (tests/test_common/session_reuse.py).

    Args:
        **llm_kwargs: Keyword arguments for ``LLM``.

    Yields:
        The LLM, which is shut down when the context exits.
    """
    with LLM(**llm_kwargs) as llm:
        llm.generate("A", SamplingParams(max_tokens=1))
        yield llm


def _alive(llm: LLM) -> LLM:
    """The shared LLM, or a failure naming the cause if it already died.

    When an earlier test of the class kills the engine, the next test would
    otherwise fail with an engine error that points at itself.

    Args:
        llm: The class's shared LLM.

    Returns:
        ``llm``, if its executor is neither shut down nor fatally errored.
    """
    # LLM.shutdown() drops the executor (None) rather than only stopping it.
    executor = llm._executor
    if executor is None or executor.is_shutdown():
        pytest.fail("the shared LLM died in an earlier test of this class; "
                    "that test's failure is the cause")
    return llm


@pytest.mark.gpu2
class TestLlmTp2:
    """Request-level checks on one TP2 LLM."""

    @pytest.fixture(scope="class")
    def shared_llm(self) -> Iterator[LLM]:
        with _shared_llm(model=llama_model_path,
                         tensor_parallel_size=2,
                         **return_logprobs_llm_kwargs(streaming=True)) as llm:
            yield llm

    @pytest.fixture
    def llm(self, shared_llm: LLM) -> LLM:
        return _alive(shared_llm)

    def test_logits_processor(self, llm: LLM) -> None:
        check_logits_processor(llm)

    @skip_ray
    def test_llm_return_logprobs_streaming(self, llm: LLM) -> None:
        check_llm_return_logprobs(llm,
                                  prompt_logprobs=None,
                                  logprobs=1,
                                  return_context_logits=False,
                                  return_generation_logits=False,
                                  streaming=True)


@pytest.mark.gpu2
def test_logits_processor_pp2() -> None:
    tinyllama_logits_processor_test_harness(backend="pytorch",
                                            pipeline_parallel_size=2)


@skip_ray
@pytest.mark.gpu2
@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
def test_llm_get_stats_pp2(enable_chunked_prefill: bool) -> None:
    llm_get_stats_test_harness(pp_size=2,
                               pytorch_backend=True,
                               enable_chunked_prefill=enable_chunked_prefill,
                               enable_iter_req_stats=True)


@skip_ray
@pytest.mark.gpu2
def test_llm_get_stats_async_pp2() -> None:
    # Unlike the cases above, this one streams under PP2 and sends its prompt
    # twice, so the second request runs from reused KV blocks. Its checks on
    # each request's iteration stats pass with or without that reuse.
    llm_get_stats_async_test_harness(pp_size=2, pytorch_backend=True)


@pytest.mark.gpu2
@pytest.mark.parametrize(
    "compare_pp1, async_relay, speculative_d2h",
    [
        pytest.param(True, False, False, id="pp1_reference"),
        pytest.param(False, False, False, id="default"),
        pytest.param(False, False, True, id="inline_speculative"),
        pytest.param(False, True, True, id="async_speculative"),
    ],
)
def test_llm_beam_search_pp2(compare_pp1: bool, async_relay: bool,
                             speculative_d2h: bool,
                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Beam search under pipeline parallelism returns every finalized beam.

    Only the last pipeline-parallel rank samples; the first rank, which returns
    the results, finalizes the beams from the state that rank hands over.
    """
    beam_width = 4
    max_tokens = 24
    prompts = ["A B C", "The future of the AI is"]
    monkeypatch.setenv("TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
                       "1" if async_relay else "0")
    sampling_params = SamplingParams(max_tokens=max_tokens,
                                     n=beam_width,
                                     best_of=beam_width,
                                     use_beam_search=True,
                                     logprobs=True)
    llm_kwargs = dict(max_batch_size=len(prompts))
    reference_outputs = None
    if compare_pp1:
        llm_kwargs.update(max_batch_size=1,
                          disable_overlap_scheduler=True,
                          cuda_graph_config=None)
        with LLM(model=llama_model_path,
                 kv_cache_config=global_kvcache_config,
                 pipeline_parallel_size=1,
                 max_beam_width=beam_width,
                 **llm_kwargs) as llm:
            reference_outputs = llm.generate(prompts,
                                             sampling_params=sampling_params)
    with LLM(model=llama_model_path,
             kv_cache_config=global_kvcache_config,
             pipeline_parallel_size=2,
             max_beam_width=beam_width,
             enable_speculative_beam_history_d2h=speculative_d2h,
             **llm_kwargs) as llm:
        outputs = llm.generate(prompts, sampling_params=sampling_params)

    assert len(outputs) == len(prompts)
    if reference_outputs is not None:
        assert len(reference_outputs) == len(prompts)
        for prompt, output, reference in zip(prompts, outputs,
                                             reference_outputs):
            assert len(reference.outputs) == beam_width, prompt
            reference_by_tokens = {
                tuple(beam.token_ids): beam
                for beam in reference.outputs
            }
            assert len(reference_by_tokens) == beam_width, prompt
            assert {tuple(beam.token_ids)
                    for beam in output.outputs
                    } == set(reference_by_tokens), prompt
            reference_scores = [
                beam.cumulative_logprob for beam in reference.outputs
            ]
            assert None not in reference_scores, prompt
            assert reference_scores == sorted(reference_scores,
                                              reverse=True), prompt
            for beam in output.outputs:
                reference_beam = reference_by_tokens[tuple(beam.token_ids)]
                assert beam.cumulative_logprob == pytest.approx(
                    reference_beam.cumulative_logprob, rel=1e-4,
                    abs=1e-4), prompt
                assert len(beam.logprobs) == len(
                    reference_beam.logprobs), prompt
                for token_id, actual, expected in zip(beam.token_ids,
                                                      beam.logprobs,
                                                      reference_beam.logprobs):
                    assert actual[token_id].logprob == pytest.approx(
                        expected[token_id].logprob, rel=1e-4, abs=1e-4), prompt
    for prompt, output in zip(prompts, outputs):
        beams = output.outputs
        assert len(beams) == beam_width, prompt
        # Finalized beams are distinct paths, best first.
        assert len({tuple(beam.token_ids) for beam in beams}) == beam_width
        cumulative = [beam.cumulative_logprob for beam in beams]
        assert None not in cumulative, prompt
        assert cumulative == sorted(cumulative, reverse=True), prompt
        for beam in beams:
            assert 0 < len(beam.token_ids) <= max_tokens, prompt
            assert len(beam.logprobs) == len(beam.token_ids), prompt
            token_logprobs = [
                next(iter(position.values())).logprob
                for position in beam.logprobs
            ]
            assert sum(token_logprobs) == pytest.approx(beam.cumulative_logprob,
                                                        rel=1e-4,
                                                        abs=1e-4), prompt


def _context_requests_per_rank(llm: LLM) -> Dict[int, int]:
    """Context requests each attention-DP rank scheduled since the last call.

    One per request (no chunking), from the iteration stats that arrived.

    Args:
        llm: An attention-DP LLM with iteration stats on.

    Returns:
        Attention-DP rank -> context requests it ran.
    """
    time.sleep(2)  # as llm_get_stats_test_harness: let the stats arrive
    counts: Dict[int, int] = {}
    for stats in llm.get_stats(2):
        stats = json.loads(stats) if isinstance(stats, str) else stats
        rank = stats["attentionDpRank"]
        counts[rank] = counts.get(
            rank, 0) + stats["inflightBatchingStats"]["numContextRequests"]
    return {rank: n for rank, n in counts.items() if n}


@skip_ray
@pytest.mark.gpu2
def test_llm_attention_dp_home_wait_tp2():
    """Home-wait runs every turn of a conversation on its home rank.

    Conversation-affinity routing with home-wait on 2-GPU attention DP.

    With one request slot per rank, later turns of a conversation wait for
    their full home rank (the rank its first turn ran on), even while the
    other rank is free: the per-rank context requests of the turns are three
    per conversation homed there. Each turn completes with the same greedy
    output as its first turn.
    """
    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.llmapi import AttentionDpConfig

    prompts = {
        "conv-a": "The capital of France is",
        "conv-b": "One, two, three, four,"
    }
    params = SamplingParams(max_tokens=8, temperature=0, end_id=-1)
    with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            tensor_parallel_size=2,
            enable_attention_dp=True,
            max_batch_size=1,
            enable_iter_perf_stats=True,
            attention_dp_config=AttentionDpConfig(
                kv_cache_routing_conversation_affinity=True,
                # More rounds than the six turns take on one rank, so that
                # no turn overflows to the free rank.
                kv_cache_routing_home_wait_rounds=1000)) as llm:
        _context_requests_per_rank(llm)  # drop any warmup rows
        first, home = {}, {}
        for conv, prompt in prompts.items():
            first[conv] = llm.generate(
                prompt,
                params,
                conversation_params=ConversationParams(
                    conversation_id=conv)).outputs[0].token_ids
            ranks = list(_context_requests_per_rank(llm))
            assert len(ranks) == 1, (conv, ranks)
            home[conv] = ranks[0]
        convs = [conv for conv in prompts for _ in range(3)]
        results = llm.generate([prompts[conv] for conv in convs],
                               params,
                               conversation_params=[
                                   ConversationParams(conversation_id=conv)
                                   for conv in convs
                               ])
        per_rank = _context_requests_per_rank(llm)
    for conv, result in zip(convs, results):
        assert len(first[conv]) == 8
        assert result.outputs[0].token_ids == first[conv], conv
    expected: Dict[int, int] = {}
    for conv in convs:
        expected[home[conv]] = expected.get(home[conv], 0) + 1
    assert per_rank == expected, (home, per_rank)


@skip_ray
@pytest.mark.gpu2
def test_scheduled_pooling_tp2():
    llm_kwargs = dict(model=get_model_path("Qwen3/Qwen3-Embedding-0.6B"),
                      model_kwargs={"architectures": ["Qwen3ForTextEmbedding"]},
                      max_seq_len=2048,
                      max_batch_size=1)
    prompts = [
        "Hello, my name is", "The president of the United States is",
        "The capital of France is", "The future of AI is"
    ]
    params = SamplingParams(max_tokens=1, return_context_logits=True)

    with LLM(**llm_kwargs, tensor_parallel_size=2) as llm:
        sharded = [
            output.context_logits.float().cpu()
            for output in llm.generate(prompts, sampling_params=params)
        ]
        futures = [
            llm.generate_async(prompts[i % len(prompts)],
                               sampling_params=params) for i in range(50)
        ]
        futures[-1].abort()
        finished = [
            future.result(timeout=60).outputs[0].finish_reason
            for future in futures
        ]
        # A forward after the abort runs on both ranks only if they dropped the same request.
        after_abort = llm.generate(prompts[:1], sampling_params=params)
    with LLM(**llm_kwargs) as llm:
        single = [
            output.context_logits.float().cpu()
            for output in llm.generate(prompts, sampling_params=params)
        ]

    # The abort may land before or after the request's forward.
    assert finished[:-1] == ["length"] * 49
    assert finished[-1] in ("cancelled", "length")
    sharded.append(after_abort[0].context_logits.float().cpu())
    for got, expected in zip(sharded, single + single[:1]):
        assert torch.nn.functional.cosine_similarity(got.flatten(),
                                                     expected.flatten(),
                                                     dim=0) > 0.999


@skip_ray
@pytest.mark.gpu4
def test_llm_get_stats_pp4_chunked_prefill() -> None:
    # The PP2 cases cover the stats with and without chunking. PP4 adds ranks
    # that both receive from the previous rank and send to the next, and
    # chunking sends the request's context through them as two microbatches.
    llm_get_stats_test_harness(pp_size=4,
                               pytorch_backend=True,
                               enable_chunked_prefill=True,
                               enable_iter_req_stats=True)


# RPC builds rank 0's engine on another thread. Reusing IPC workers would
# leave asymmetric thread-local allreduce caches across the ranks.
@skip_ray
@pytest.mark.gpu2
@pytest.mark.private_mpi_session
class TestLlmRpcTp2:
    """Generation through the RPC orchestrator on one TP2 LLM."""

    @pytest.fixture(scope="class")
    def shared_llm(self) -> Iterator[LLM]:
        with _shared_llm(model=llama_model_path,
                         kv_cache_config=global_kvcache_config,
                         orchestrator_type="rpc",
                         tensor_parallel_size=2) as llm:
            assert isinstance(llm._executor, GenerationExecutorRpcProxy)
            yield llm

    @pytest.fixture
    def llm(self, shared_llm: LLM) -> LLM:
        return _alive(shared_llm)

    def test_llm_rpc(self, llm: LLM) -> None:
        res = llm.generate("Tell me a joke",
                           sampling_params=SamplingParams(max_tokens=10,
                                                          end_id=-1))
        print(f"get result: {res}")

        assert isinstance(res, RequestOutput)  # one prompt in, one output out
        assert len(res.outputs) == 1
        assert len(res.outputs[0].token_ids) == 10

    @pytest.mark.asyncio
    async def test_llm_rpc_streaming(self, llm: LLM) -> None:

        async def token_counts() -> list[int]:
            return [
                len(output.outputs[0].token_ids)
                async for output in llm.generate_async(
                    "Tell me a joke",
                    sampling_params=SamplingParams(max_tokens=10, end_id=-1),
                    streaming=True)
            ]

        counts = await asyncio.wait_for(token_counts(), timeout=60)
        # The tokens arrive over several responses, ending with all ten.
        assert len(counts) > 1, counts
        assert counts == sorted(counts) and counts[-1] == 10, counts


@pytest.mark.gpu2
@pytest.mark.no_xdist
@pytest.mark.parametrize(("bounce_mb", "preserve"), [(0, False), (32, False),
                                                     (0, True)])
@skip_ray
def test_tp2_nixl_kv_sleep(monkeypatch: pytest.MonkeyPatch, bounce_mb: int,
                           preserve: bool) -> None:
    """Refresh both ranks' NIXL registrations with a stable bootstrap endpoint."""
    from tensorrt_llm.disaggregated_params import (DisaggregatedParams,
                                                   DisaggScheduleStyle)
    from tensorrt_llm.llmapi import (CacheTransceiverConfig, KvCacheConfig,
                                     SleepConfig)

    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "0")
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "0")

    max_tokens = 4096
    # Qwen3-0.6B has 28 layers and four 128-wide KV heads per TP rank in BF16.
    pool_bytes = max_tokens * 28 * 4 * 128 * 2 * 2

    def engine(*, enable_sleep: bool) -> LLM:
        sleep = SleepConfig(
            restore_modes={"kv_cache": "CPU"}) if preserve else SleepConfig()
        return LLM(
            model=get_model_path("Qwen3/Qwen3-0.6B"),
            tensor_parallel_size=2,
            load_format="dummy",
            max_batch_size=1,
            max_num_tokens=96 if preserve else 32,
            attn_backend="FLASHINFER" if preserve else "TRTLLM",
            dtype="bfloat16",
            max_seq_len=max_tokens,
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2=True,
                enable_block_reuse=preserve and enable_sleep,
                tokens_per_block=64,
                host_cache_size=2 *
                pool_bytes if preserve and enable_sleep else None,
                max_tokens=max_tokens),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL",
                transceiver_runtime="PYTHON",
                kv_cache_bounce_size_mb=bounce_mb,
                # Matching TP layouts can pack all layers into one block descriptor.
                agent_bounce_params={
                    "min_descriptor_count": "1",
                    "max_average_descriptor_size": f"{bounce_mb}MB",
                } if bounce_mb else None,
                enable_kv_sleep=enable_sleep),
            sleep_config=sleep if enable_sleep else None,
        )

    with engine(enable_sleep=False) as ctx, engine(enable_sleep=True) as llm:
        endpoint = ctx._executor.get_disaggregated_params(
        )["ctx_info_endpoint"][0]

        def handoff(rid: int) -> list[int]:
            style = DisaggScheduleStyle.GENERATION_FIRST
            generation = llm.generate_async(
                [1, 2, 3],
                SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True),
                disaggregated_params=DisaggregatedParams(
                    request_type="generation_only",
                    ctx_request_id=rid,
                    disagg_request_id=rid,
                    schedule_style=style,
                    ctx_info_endpoint=endpoint))
            context = ctx.generate_async(
                [1, 2, 3],
                SamplingParams(max_tokens=1, temperature=0.0),
                disaggregated_params=DisaggregatedParams(
                    request_type="context_only",
                    disagg_request_id=rid,
                    schedule_style=style))
            assert context.result(timeout=30).finished
            tokens = generation.result(timeout=30).outputs[0].token_ids
            assert len(tokens) == 2
            return list(tokens)

        expected = handoff(1 << 40)

        def cached_prefix() -> tuple[int, list[int]]:
            result = llm.generate_async(
                list(range(65)),
                SamplingParams(max_tokens=1,
                               temperature=0.0)).result(timeout=30)
            return result.cached_tokens, list(result.outputs[0].token_ids)

        expected_prefix = None
        if preserve:
            hits, expected_prefix = cached_prefix()
            assert hits == 0
            assert len(expected_prefix) == 1
        old_endpoint = llm._executor.get_disaggregated_params(
        )["ctx_info_endpoint"]
        assert old_endpoint

        def worker_fds() -> dict[int, int]:
            counts = {}
            for engine in (ctx, llm):
                monitor = engine._executor._worker_process_monitor
                for worker in (*monitor._pidfd_to_identity.values(),
                               *monitor._procfs_identities):
                    counts[worker.pid] = len(
                        os.listdir(f"/proc/{worker.pid}/fd"))
            assert len(counts) == 4
            return counts

        baseline: dict[int, int] = {}
        for cycle in range(4 if preserve else 1):
            before = [torch.cuda.mem_get_info(device)[0] for device in range(2)]
            llm.release(["kv_cache"])
            assert llm.get_memory_status().state == "parked"
            for device, free in enumerate(before):
                released = torch.cuda.mem_get_info(device)[0] - free
                assert released >= 0.8 * pool_bytes, (device, released,
                                                      pool_bytes)
            if cycle == 0:
                with pytest.raises(ValueError,
                                   match="Invalid runtime memory tag"):
                    llm.resume(["invalid"])
                assert llm.get_memory_status().state == "parked"
            llm.resume()
            assert llm.get_memory_status().state == "running"
            assert llm._executor.get_disaggregated_params(
            )["ctx_info_endpoint"] == old_endpoint
            if preserve:
                hits, tokens = cached_prefix()
                assert hits >= 64
                assert tokens == expected_prefix
            assert handoff((1 << 40) + 1 + cycle) == expected
            if preserve:
                if cycle == 0:
                    baseline = worker_fds()
                else:
                    # Allow one registration's headroom (16 descriptors per peer rank).
                    for pid, count in worker_fds().items():
                        assert count <= baseline[pid] + 32, (pid, baseline[pid],
                                                             count)
