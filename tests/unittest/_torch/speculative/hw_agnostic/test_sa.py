# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import gc
import unittest

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.suffix_automaton import SAConfig, SuffixAutomatonManager
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, SADecodingConfig
from tensorrt_llm.mapping import Mapping

# Repetitive prompt that encourages multi-token SA acceptance.
SA_PROMPTS = [
    "Count from 1 to 50: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, "
    "16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, "
    "34, 35,",
]


def _make_sa_sampling_params() -> SamplingParams:
    return SamplingParams(max_tokens=64, ignore_eos=True, temperature=0, return_perf_metrics=True)


def _sa_common_config(disable_overlap_scheduler: bool, use_cuda_graph: bool) -> dict:
    return dict(
        model=llm_models_root() / "llama-3.1-model" / "Meta-Llama-3.1-8B",
        backend="pytorch",
        attn_backend="TRTLLM",
        disable_overlap_scheduler=disable_overlap_scheduler,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1]) if use_cuda_graph else None,
        max_batch_size=1,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=2048),
        max_num_tokens=1024,
        enable_iter_perf_stats=True,
    )


def _generate_graph_and_eager(
    llm: LLM,
    patch: pytest.MonkeyPatch,
    prompts: list[str],
    make_params,
) -> tuple[list, list]:
    """Run CUDA-graph then eager generation on ``llm`` and verify graph replay toggled."""
    assert isinstance(llm._executor, BaseWorker)
    assert llm._executor.engine is not None
    model_engine = llm._executor.engine.model_engine
    runner = model_engine.cuda_graph_runner
    graphs = model_engine._runner._graphs
    orig_replay = runner.replay
    replayed: list = []

    def _record_replay(key, current_inputs, **kwargs):
        replayed.append(key)
        return orig_replay(key, current_inputs, **kwargs)

    patch.setattr(runner, "replay", _record_replay)
    try:
        results_graph = llm.generate(prompts, make_params())
        assert replayed, "Expected CUDA graph replay during the graph pass"
        replayed.clear()
        with graphs.no_cuda_graph():
            results_eager = llm.generate(prompts, make_params())
        assert not replayed, "Expected no CUDA graph replay inside no_cuda_graph()"
        return results_graph, results_eager
    finally:
        patch.setattr(runner, "replay", orig_replay)


@pytest.fixture(scope="module")
def llama_sa_ref_outputs() -> dict[tuple[bool, bool], list[str]]:
    """Compute greedy reference outputs once for (disable_overlap, use_cuda_graph) combinations."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 20:
        pytest.skip("Not enough memory to load target model")

    refs: dict[tuple[bool, bool], list[str]] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        for disable_overlap in (False, True):
            llm_ref = LLM(**_sa_common_config(disable_overlap, use_cuda_graph=True))
            try:
                results_graph, results_eager = _generate_graph_and_eager(
                    llm_ref, patch, SA_PROMPTS, _make_sa_sampling_params
                )
                refs[(disable_overlap, True)] = [r.outputs[0].text for r in results_graph]
                refs[(disable_overlap, False)] = [r.outputs[0].text for r in results_eager]
            finally:
                llm_ref.shutdown()
                del llm_ref
                gc.collect(2)
                torch.cuda.empty_cache()
    return refs


def _verify_sa_outputs(
    results_spec: list,
    generated_text_ref: list[str],
) -> None:
    generated_text_spec = [r.outputs[0].text for r in results_spec]
    for i, (text_spec, text_ref) in enumerate(
        zip(generated_text_spec, generated_text_ref, strict=True)
    ):
        assert text_spec == text_ref, (
            f"Prompt {i}: Spec decode result differs from baseline.\n"
            f"Spec: {text_spec}\nRef: {text_ref}"
        )

    total_draft = 0
    total_accepted = 0
    has_draft_accept = False
    for r in results_spec:
        perf = r.outputs[0].request_perf_metrics
        assert perf is not None and perf.speculative_decoding is not None, (
            "Expected per-request speculative_decoding perf metrics with return_perf_metrics=True"
        )
        total_draft += perf.speculative_decoding.total_draft_tokens
        total_accepted += perf.speculative_decoding.total_accepted_draft_tokens
        per_pos = r.per_pos_accepted
        if per_pos is not None and len(per_pos) > 0 and per_pos[0] > 0:
            has_draft_accept = True

    assert total_draft > 0, "SA should produce draft tokens"
    assert total_accepted > 0, (
        f"SA should accept some draft tokens. "
        f"Got {total_accepted} accepted out of {total_draft} drafted"
    )
    assert has_draft_accept, (
        "Expected at least one step accepting a draft token (per_pos_accepted[0] > 0, i.e. "
        "acceptanceLength > 1) on repetitive pattern; "
        f"got per_pos_accepted={[r.per_pos_accepted for r in results_spec]}"
    )


# Test parameter combinations:
# - disable_overlap_scheduler: Controls scheduler mode (False=overlap enabled)
# - max_matching_ngram_size: SA matching mode (2=fixed size, -1=longest match)
# - use_cuda_graph: True tests both CUDA graph and eager via no_cuda_graph() on one engine
#
# NOTE: FLASHINFER target decode supports multiple queries per request, but
# non-shared one-engine modes still require a separate draft KV cache. The
# draft KV metadata/manager swap is currently implemented only for TRTLLM
# attention. Shared-target-KV modes use a separate FlashInfer metadata view.
@pytest.mark.parametrize(
    "disable_overlap_scheduler,max_matching_ngram_size,use_cuda_graph",
    [
        (False, 2, True),
        (True, 2, True),
        (False, -1, False),
    ],
)
@pytest.mark.high_cuda_memory
def test_llama_sa(
    llama_sa_ref_outputs: dict[tuple[bool, bool], list[str]],
    disable_overlap_scheduler: bool,
    max_matching_ngram_size: int,
    use_cuda_graph: bool,
) -> None:
    """Test SA (Suffix Automaton) speculative decoding correctness and acceptance rate.

    Verifies:
    1. Speculative decoding produces identical results to baseline
    2. SA drafting produces draft tokens that get accepted
    3. Per-pass acceptance holds in both CUDA-graph and eager modes
    """
    spec_config = SADecodingConfig(
        max_draft_len=4,
        max_matching_ngram_size=max_matching_ngram_size,
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm_spec = LLM(
            **_sa_common_config(disable_overlap_scheduler, use_cuda_graph=use_cuda_graph),
            speculative_config=spec_config,
        )
        try:
            if use_cuda_graph:
                results_graph, results_eager = _generate_graph_and_eager(
                    llm_spec, patch, SA_PROMPTS, _make_sa_sampling_params
                )
            else:
                results_graph = None
                results_eager = llm_spec.generate(SA_PROMPTS, _make_sa_sampling_params())
        finally:
            llm_spec.shutdown()
            del llm_spec
            gc.collect(2)
            torch.cuda.empty_cache()

    if use_cuda_graph:
        assert results_graph is not None
        _verify_sa_outputs(results_graph, llama_sa_ref_outputs[(disable_overlap_scheduler, True)])
    _verify_sa_outputs(results_eager, llama_sa_ref_outputs[(disable_overlap_scheduler, False)])


@pytest.mark.cpu_only
@pytest.mark.parametrize("max_matching_ngram_size", [2, 4, -1])
def test_sa_config_validation(max_matching_ngram_size: int):
    """Test SADecodingConfig validation."""
    # Valid configuration
    config = SADecodingConfig(
        max_draft_len=4,
        max_matching_ngram_size=max_matching_ngram_size,
    )
    assert config.max_matching_ngram_size == max_matching_ngram_size


@pytest.mark.cpu_only
def test_sa_config_invalid_zero():
    """Test that max_matching_ngram_size=0 raises error for SA."""
    with pytest.raises(ValueError, match="max_matching_ngram_size must be"):
        SADecodingConfig(
            max_draft_len=4,
            max_matching_ngram_size=0,
        )


@pytest.mark.cpu_only
def test_sa_never_gets_a_separate_draft_kv_cache():
    """SA is one-engine but weight-free: no draft model, no draft KV cache.

    Without the SA exemption the executor builds a zero-layer draft KV cache
    manager for it and splits the KV budget with that manager.
    """
    from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
    from tensorrt_llm._torch.speculative.sa_worker import SAWorker
    from tensorrt_llm._torch.speculative.utils import (
        get_num_extra_kv_tokens,
        get_num_spec_layers,
        get_spec_worker,
    )

    config = SADecodingConfig(max_draft_len=4)
    assert config.spec_dec_mode.use_one_engine()
    assert should_use_separate_draft_kv_cache(config) is False
    assert get_num_spec_layers(config) == 0
    # The extra tokens are the target's own reservation for the draft window.
    assert get_num_extra_kv_tokens(config) == 3
    mapping = Mapping()
    worker = get_spec_worker(config, model_config=None, mapping=mapping)
    assert isinstance(worker, SAWorker)
    # The worker keeps the mapping its non-finite check agrees over (Helix repurposes CP as TP in it).
    assert worker.mapping is mapping


class _FakeSARequest:
    """Minimal request stand-in for SuffixAutomatonManager.prepare_resources.

    Provides only the attributes/methods that prepare_resources and
    free_resources touch. Mirrors an LlmRequest on a disaggregated
    generation server, where the request skips the context phase
    (DISAGG_GENERATION_INIT) and is scheduled directly as a generation
    request with LLMREQUEST_TYPE_GENERATION_ONLY type.
    """

    def __init__(
        self,
        request_id: int,
        tokens: list,
        *,
        generation_only: bool = False,
        is_dummy: bool = False,
        is_first_context_chunk: bool = True,
    ):
        self.request_id = request_id
        self._tokens = list(tokens)
        self._generation_only = generation_only
        self.is_dummy = is_dummy
        self.is_first_context_chunk = is_first_context_chunk

    def get_tokens(self, beam: int) -> list:
        assert beam == 0
        return list(self._tokens)

    @property
    def is_generation_only_request(self) -> bool:
        return self._generation_only


class TestSADisaggGenInit:
    """CPU-only tests for the disagg-generation SA init path.

    On a disagg generation server, requests never appear as context
    requests, so prepare_resources must build the automaton from the
    generation request's token history (prompt + first generated token).
    These tests exercise only host-side automaton construction and slot
    bookkeeping; no GPU workspace is allocated.
    """

    @staticmethod
    def _make_manager(max_slots: int = 8) -> SuffixAutomatonManager:
        config = SAConfig(max_seq_len=1024, max_slots=max_slots)
        return SuffixAutomatonManager(config, max_num_requests=max_slots)

    def test_disagg_gen_request_initializes_automaton(self):
        """A generation-only request must be initialized from its tokens."""
        manager = self._make_manager()
        try:
            # Prompt tokens + first generated token (appended by
            # _prepare_disagg_gen_transmission_complete on the gen server).
            tokens = [1, 2, 3, 4, 5, 1, 2, 3] + [6]
            req = _FakeSARequest(7, tokens, generation_only=True)

            batch = ScheduledRequests()
            batch.generation_requests = [req]

            free_slots_before = len(manager._free_slots)
            manager.prepare_resources(batch)

            assert req.request_id in manager._initialized_requests
            assert req.request_id in manager._request_to_slot
            assert req.request_id in manager._host_states_native
            assert req.request_id in manager._pending_copies
            assert len(manager._free_slots) == free_slots_before - 1

            # A second prepare_resources with the same request (every
            # subsequent decode iteration) must be a no-op: same slot, no
            # extra slot consumed, host state not rebuilt.
            slot = manager._request_to_slot[req.request_id]
            state = manager._host_states_native[req.request_id]
            manager.prepare_resources(batch)
            assert manager._request_to_slot[req.request_id] == slot
            assert manager._host_states_native[req.request_id] is state
            assert len(manager._free_slots) == free_slots_before - 1
        finally:
            manager.shutdown()

    def test_regular_and_dummy_generation_requests_are_skipped(self):
        """Only disagg (generation-only) non-dummy requests are initialized."""
        manager = self._make_manager()
        try:
            regular_gen = _FakeSARequest(1, [1, 2, 3], generation_only=False)
            dummy_gen = _FakeSARequest(2, [1, 2, 3], generation_only=True, is_dummy=True)

            batch = ScheduledRequests()
            batch.generation_requests = [regular_gen, dummy_gen]

            free_slots_before = len(manager._free_slots)
            manager.prepare_resources(batch)

            assert regular_gen.request_id not in manager._initialized_requests
            assert dummy_gen.request_id not in manager._initialized_requests
            assert len(manager._free_slots) == free_slots_before
        finally:
            manager.shutdown()

    def test_context_initialized_request_not_reinitialized_in_generation(self):
        """Aggregated flow: context-phase init must not be redone in generation."""
        manager = self._make_manager()
        try:
            req = _FakeSARequest(3, [10, 20, 30], generation_only=False)

            ctx_batch = ScheduledRequests()
            ctx_batch.context_requests_last_chunk = [req]
            manager.prepare_resources(ctx_batch)
            slot = manager._request_to_slot[req.request_id]
            state = manager._host_states_native[req.request_id]

            # The same request later shows up as a generation request.
            gen_batch = ScheduledRequests()
            gen_batch.generation_requests = [req]
            manager.prepare_resources(gen_batch)

            assert manager._request_to_slot[req.request_id] == slot
            assert manager._host_states_native[req.request_id] is state
        finally:
            manager.shutdown()

    def test_free_resources_after_disagg_gen_init(self):
        """free_resources must fully release slots/bookkeeping for the gen path."""
        manager = self._make_manager()
        try:
            req = _FakeSARequest(4, [1, 2, 3, 4], generation_only=True)

            batch = ScheduledRequests()
            batch.generation_requests = [req]

            free_slots_before = len(manager._free_slots)
            manager.prepare_resources(batch)
            manager.free_resources(req)

            assert req.request_id not in manager._initialized_requests
            assert req.request_id not in manager._request_to_slot
            assert req.request_id not in manager._host_states_native
            assert req.request_id not in manager._pending_copies
            assert len(manager._free_slots) == free_slots_before

            # The request can be initialized again from scratch.
            manager.prepare_resources(batch)
            assert req.request_id in manager._initialized_requests
        finally:
            manager.shutdown()

    def test_disagg_gen_init_defers_to_generation_schedule(self):
        """Ctx/gen spec split: init must NOT happen at _prepare_disagg_gen_resources.

        The executor's _prepare_disagg_gen_resources routes DISAGG_GENERATION_INIT
        requests through prepare_resources as context_requests_last_chunk
        BEFORE the ctx server's first generated token has been appended
        (that happens later, in _prepare_disagg_gen_transmission_complete).
        Initializing there would freeze the automaton at prompt-only —
        permanently missing the ctx first token relative to an aggregated
        run — and pin an SA slot for the whole KV-transfer duration. The
        context loop must skip generation-only requests and let the
        generation loop initialize them with the full token history.
        """
        manager = self._make_manager()
        try:
            prompt = [1, 2, 3, 4, 5]
            req = _FakeSARequest(11, prompt, generation_only=True)

            # Phase 1: _prepare_disagg_gen_resources — request arrives as a
            # context_requests_last_chunk entry with prompt-only tokens.
            init_batch = ScheduledRequests()
            init_batch.context_requests_last_chunk = [req]

            free_slots_before = len(manager._free_slots)
            manager.prepare_resources(init_batch)

            assert req.request_id not in manager._initialized_requests
            assert req.request_id not in manager._request_to_slot
            # No SA slot pinned during the KV transfer.
            assert len(manager._free_slots) == free_slots_before

            # Phase 2: transmission complete — the executor appends the ctx
            # first token and the request is scheduled as a generation
            # request. Init must now use the FULL history.
            req._tokens.append(6)

            seen_tokens = {}
            orig_add_request = manager.add_request

            def spy_add_request(request_id, context_tokens):
                seen_tokens[request_id] = list(context_tokens)
                return orig_add_request(request_id, context_tokens)

            manager.add_request = spy_add_request
            gen_batch = ScheduledRequests()
            gen_batch.generation_requests = [req]
            manager.prepare_resources(gen_batch)
            manager.add_request = orig_add_request

            assert req.request_id in manager._initialized_requests
            assert seen_tokens[req.request_id] == prompt + [6]
        finally:
            manager.shutdown()


@pytest.mark.post_merge
@pytest.mark.cpu_only
class TestKdaReplaySeedOnDisaggTransfer(unittest.TestCase):
    """seed_kda_replay_caches_for_disagg_gen must mirror
    _sync_kda_replay_conv_window for transferred requests: committed conv
    window seeded from the (transferred) conv pool, draft tail columns and
    pending-draft scratch cleared, other slots untouched."""

    L, SLOTS, D, W, M, NHEADS = 2, 4, 6, 4, 2, 3

    def _make_manager(self, use_kda_replay=True):
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
            PythonMambaCacheManager,
        )

        L, SLOTS, D, W, M, NH = (self.L, self.SLOTS, self.D, self.W, self.M, self.NHEADS)
        committed = W - 1

        class _FakeSpecState:
            conv: torch.Tensor
            kda_conv_q: torch.Tensor
            kda_conv_k: torch.Tensor
            kda_conv_v: torch.Tensor
            kda_k_cache: torch.Tensor
            kda_g_cache: torch.Tensor
            kda_v_cache: torch.Tensor
            kda_beta_cache: torch.Tensor
            prev_num_accepted_tokens: torch.Tensor

        cache = _FakeSpecState()
        torch.manual_seed(0)
        cache.conv = torch.randn(L, SLOTS, 3 * D, committed)
        cache.kda_conv_q = torch.full((L, SLOTS, D, committed + M), 7.0)
        cache.kda_conv_k = torch.full((L, SLOTS, D, committed + M), 7.0)
        cache.kda_conv_v = torch.full((L, SLOTS, D, committed + M), 7.0)
        cache.kda_k_cache = torch.full((L, SLOTS, M, D), 7.0)
        cache.kda_g_cache = torch.full((L, SLOTS, M, D), 7.0)
        cache.kda_v_cache = torch.full((L, SLOTS, M, D), 7.0)
        cache.kda_beta_cache = torch.full((L, SLOTS, M, NH), 7.0)
        cache.prev_num_accepted_tokens = torch.full((SLOTS,), 5, dtype=torch.int32)

        mgr = PythonMambaCacheManager.__new__(PythonMambaCacheManager)
        mgr._use_kda_replay_update = use_kda_replay
        mgr.SpeculativeState = _FakeSpecState
        mgr.mamba_cache = cache
        mgr.mamba_cache_index = {101: 1, 202: 3}
        return mgr, cache

    def test_seeds_committed_window_and_clears_scratch(self):
        mgr, cache = self._make_manager()
        committed = self.W - 1
        conv_before = cache.conv.clone()
        mgr.seed_kda_replay_caches_for_disagg_gen([101, 202])
        d = self.D
        for slot in (1, 3):
            for kda, lo, hi in (
                (cache.kda_conv_q, 0, d),
                (cache.kda_conv_k, d, 2 * d),
                (cache.kda_conv_v, 2 * d, 3 * d),
            ):
                torch.testing.assert_close(
                    kda[:, slot, :, :committed], conv_before[:, slot, lo:hi].to(kda.dtype)
                )
                assert (kda[:, slot, :, committed:] == 0).all()
            assert (cache.kda_k_cache[:, slot] == 0).all()
            assert (cache.kda_g_cache[:, slot] == 0).all()
            assert (cache.kda_v_cache[:, slot] == 0).all()
            assert (cache.kda_beta_cache[:, slot] == 0).all()
            assert cache.prev_num_accepted_tokens[slot] == 0
        # Conv pool itself must not be modified.
        torch.testing.assert_close(cache.conv, conv_before)
        # Untouched slots keep their contents.
        for slot in (0, 2):
            assert (cache.kda_conv_q[:, slot] == 7.0).all()
            assert (cache.kda_k_cache[:, slot] == 7.0).all()
            assert (cache.kda_g_cache[:, slot] == 7.0).all()
            assert cache.prev_num_accepted_tokens[slot] == 5

    def test_noop_without_kda_replay_or_unknown_ids(self):
        mgr, cache = self._make_manager(use_kda_replay=False)
        mgr.seed_kda_replay_caches_for_disagg_gen([101])
        assert (cache.kda_conv_q == 7.0).all()

        mgr2, cache2 = self._make_manager()
        mgr2.seed_kda_replay_caches_for_disagg_gen([999])  # not in index
        assert (cache2.kda_conv_q == 7.0).all()


if __name__ == "__main__":
    unittest.main()
