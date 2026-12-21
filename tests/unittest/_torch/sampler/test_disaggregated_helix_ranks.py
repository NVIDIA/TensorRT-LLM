# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Each CP rank of a disaggregated Helix generation server holds its own slice of
the prompt. These tests check that every rank stops, watermarks and drafts a
request as the request without Helix does."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_utils
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import (
    helix_max_slice_len,
    merge_helix_requests,
    merge_requests_to_llm_requests,
)
from tensorrt_llm._torch.pyexecutor.sampler.finish_reasons import FinishReasonsHandler
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import (
    max_token_room,
    meet_max_token_stop_criteria,
    meet_stop_token_criteria,
)
from tensorrt_llm._torch.pyexecutor.sampler.watermark import WatermarkHandler
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative import logit_edits
from tensorrt_llm._torch.speculative import utils as spec_utils
from tensorrt_llm._torch.speculative.logit_edits import LogitEditState
from tensorrt_llm._torch.speculative.ngram import NGramDrafter, NGramPoolManager
from tensorrt_llm._torch.speculative.suffix_automaton import SAConfig, SuffixAutomatonManager
from tensorrt_llm.bindings import executor as tllme
from tensorrt_llm.llmapi import (
    AutoDecodingConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SAEnhancerConfig,
    SaveHiddenStatesDecodingConfig,
    UserProvidedDecodingConfig,
)
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.watermark.config import WatermarkConfig

# 7 blocks of 2 tokens over 4 ranks: the slices are [3, 3, 2, 3], [4, 5, 15, 0],
# [9, 9, 6] and [9, 1].
PROMPT = [3, 3, 4, 5, 9, 9, 9, 1, 2, 3, 15, 0, 6]
CP_SIZE = 4


# Over 8 ranks the last one holds none of the prompt.
CP_SIZES = pytest.mark.parametrize("cp_size", [4, 8], ids=["cp4", "cp8_with_an_empty_rank"])


def _requests(
    watermark_config: WatermarkConfig | None = None,
    drafter_reads_prompt: bool = False,
    *,
    prompt: list[int] = PROMPT,
    cp_size: int = CP_SIZE,
    tokens_per_block: int = 2,
    **request_args: object,
) -> list[LlmRequest]:
    """The request without Helix, then its parent on every CP rank."""
    item = RequestQueueItem(
        id=1, request=tllme.Request(input_token_ids=prompt, **request_args), child_req_ids=[]
    )
    (unsliced,) = merge_requests_to_llm_requests([item], exclude_last_generation_logits=False)
    ranks = [
        merge_helix_requests(
            [item],
            cp_rank=cp_rank,
            cp_size=cp_size,
            tokens_per_block=tokens_per_block,
            exclude_last_generation_logits=False,
            watermark_config=watermark_config,
            drafter_reads_prompt=drafter_reads_prompt,
        )[0]
        for cp_rank in range(cp_size)
    ]
    assert len({tuple(request.get_tokens(0)) for request in ranks}) == cp_size
    return [unsliced, *ranks]


def _finish_reasons_handler(max_seq_len: int) -> FinishReasonsHandler:
    """A FinishReasonsHandler without its device buffers, which admission does not use."""
    handler = FinishReasonsHandler.__new__(FinishReasonsHandler)
    handler._update_sizes(
        max_num_sequences=2, max_beam_width=1, max_tokens=1, max_seq_len=max_seq_len
    )
    handler._stop_word_allocations = {}
    handler._stop_word_history_slots = set()
    handler._stop_word_allocation_generation = 0
    handler._temp_data = FinishReasonsHandler._TemporaryData()
    return handler


def _admitted_history(request: LlmRequest, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The stop-word history FinishReasonsHandler seeds when it admits ``request``."""
    handler = _finish_reasons_handler(max_seq_len=64)
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs: tensor)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda tensor: 0)
    request.py_seq_slot = 1
    handler.prepare_for_new_request(request)
    _, num_words, history_offset, window_length, _ = handler._temp_data.metadata[0]
    assert num_words == 1
    tensor = handler._stop_word_allocations[1].tensor
    return tensor[history_offset : history_offset + window_length].tolist()


@pytest.mark.cpu_only
@CP_SIZES
@pytest.mark.parametrize(
    "stop_word, stops_on_first, stops_on_next",
    [
        ([0, 6, 7], True, False),
        ([9, 1, 7], False, False),
        ([6, 7, 8], False, True),
        ([0, 6, 8], False, False),
    ],
    ids=[
        "spans_the_prompt_end",
        "ends_a_rank_slice",
        "ends_after_the_first_token",
        "skips_the_first_token",
    ],
)
def test_disaggregated_helix_ranks_stop_on_words_across_the_prompt_end(
    stop_word: list[int],
    stops_on_first: bool,
    stops_on_next: bool,
    cp_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A multi-token stop word is matched against the prompt tail merge_helix_requests
    keeps and the context server's first token, on the host and in the device history,
    on every rank. As in the executor, the sampler admits the generation-only request
    before the first token is appended to it."""
    histories = []
    for request in _requests(
        cp_size=cp_size,
        max_tokens=8,
        stop_words=[stop_word],
        type=tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=tllme.ContextPhaseParams([7], 1, None, None, None, None),
    ):
        history = _admitted_history(request, monkeypatch)
        request.add_new_token(7, 0)  # received from the context server
        assert meet_stop_token_criteria(request, 7) == stops_on_first
        # Admitting the request again, once it holds the token, seeds the same history.
        assert _admitted_history(request, monkeypatch) == history
        # The first sampling step shifts the window by one and appends the sampled token 8.
        window = [*history[1:], 8]
        assert (window[-len(stop_word) :] == stop_word) == stops_on_next
        histories.append(history)
    assert histories[0] == [0, 6, 7]
    assert all(history == histories[0] for history in histories)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "prompt_len, cp_size, tokens_per_block, max_seq_len",
    [(13, 4, 2, 8), (94, 2, 32, 64)],
    ids=["small_blocks", "a_rank_holds_most_of_the_prompt"],
)
def test_disaggregated_helix_ranks_stop_at_the_same_length(
    prompt_len: int, cp_size: int, tokens_per_block: int, max_seq_len: int
) -> None:
    """On KV cache manager V1 the worker caps max_tokens at max_seq_len less the largest
    prompt slice a rank holds. Every rank then stops after that many tokens, and the rank
    holding that slice reaches max_seq_len exactly, within its KV cache."""
    max_slice_len = helix_max_slice_len(prompt_len, cp_size, tokens_per_block)
    max_tokens = max_seq_len - max_slice_len
    requests = _requests(
        prompt=list(range(prompt_len)),
        cp_size=cp_size,
        tokens_per_block=tokens_per_block,
        max_tokens=max_tokens,
    )[1:]
    assert max(request.py_orig_prompt_len for request in requests) == max_slice_len
    for request in requests:
        handler = _finish_reasons_handler(max_seq_len)
        request.py_seq_slot = 1
        handler.prepare_for_new_request(request)
        assert handler.new_max_lens == [request.py_orig_prompt_len + max_tokens]
        assert max_token_room(request, max_seq_len) == max_tokens

        request.add_new_token(7, 0)  # received from the context server
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        state = SimpleNamespace(
            requests=[request],
            host=SimpleNamespace(new_tokens=torch.tensor([7]), finish_reasons=None),
        )
        sampler = SimpleNamespace(max_seq_len=max_seq_len)
        for generated in range(2, max_tokens + 1):
            assert not meet_max_token_stop_criteria(request, max_seq_len)
            # The single-beam host path of TorchSampler.
            TorchSampler._update_requests_single_beam_single_step(sampler, state)
            assert request.get_num_tokens(0) - request.py_orig_prompt_len == generated
        assert meet_max_token_stop_criteria(request, max_seq_len)
        assert request.state == LlmRequestState.GENERATION_COMPLETE
        assert request.is_finished_due_to_length
        assert request.get_num_tokens(0) <= max_seq_len


@pytest.mark.cpu_only
@CP_SIZES
@pytest.mark.parametrize("deduplicate_contexts", ["single_turn", "all"])
def test_disaggregated_helix_ranks_seed_the_watermark_from_the_whole_prompt(
    deduplicate_contexts: str, cp_size: int
) -> None:
    """The watermark context and the repeated contexts it skips start from the whole
    prompt merge_helix_requests keeps, on every rank."""
    config = WatermarkConfig(
        key=42,
        algorithm="gumbel_dual_key",
        alpha=0.5,
        context_width=3,
        deduplicate_contexts=deduplicate_contexts,
    )
    sampling = SamplingParams(temperature=1.0, seed=5)
    states = []
    for request in _requests(
        watermark_config=config,
        cp_size=cp_size,
        max_tokens=8,
        sampling_config=sampling._get_sampling_config(),
    ):
        request.add_new_token(7, 0)  # received from the context server
        request.py_seq_slot = 1
        handler = WatermarkHandler(config, max_num_sequences=2, max_seq_len=64, device="cpu")
        handler.observe([request])
        assert handler.is_enabled(1)
        rows = [handler._tail, handler._count, handler._ring, handler._route_state]
        if handler._skip is not None:
            rows.append(handler._skip)
        states.append([row[1].tolist() for row in rows])
    assert states[0][1] > 0  # the prompt holds contexts to skip
    assert all(state == states[0] for state in states)


@pytest.mark.cpu_only
@CP_SIZES
# Two tokens are generated, so 3 and 4 leave no room and room for one draft token.
@pytest.mark.parametrize(
    "max_tokens, expected",
    [(3, []), (4, [9]), (8, [9, 1, 2])],
    ids=["no_room", "room_for_one", "room_for_all"],
)
def test_disaggregated_helix_ranks_draft_ngrams_from_the_whole_prompt(
    max_tokens: int, expected: list[int], cp_size: int
) -> None:
    """The NGram drafter matches the tokens it drafts against the whole prompt
    merge_helix_requests keeps, on every rank, within the request's remaining budget."""
    spec_config = NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)
    drafts = []
    for request in _requests(drafter_reads_prompt=True, cp_size=cp_size, max_tokens=max_tokens):
        for token in (9, 9):  # the first received from the context server
            request.add_new_token(token, 0)
        drafter = NGramDrafter(spec_config, NGramPoolManager(spec_config, max_num_requests=1))
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        drafter.prepare_draft_tokens(batch)
        drafts.append(request.py_draft_tokens)
    # The prompt continues 9 9 with 9 1 2.
    assert drafts[0] == expected
    assert all(draft == drafts[0] for draft in drafts)


@pytest.mark.cpu_only
@CP_SIZES
@pytest.mark.parametrize("path", ["drafter", "enhancer"])
# A request the generation server prefills itself (conditional disaggregation) is
# sliced as well, and starts its automaton in its first context chunk.
@pytest.mark.parametrize("schedule", ["generation_only", "local_context"])
def test_disaggregated_helix_ranks_build_the_suffix_automaton_from_the_whole_prompt(
    schedule: str, path: str, cp_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The suffix automaton is built from the whole prompt merge_helix_requests keeps,
    on every rank: by the SA drafter and by the SA enhancer of another speculative mode."""
    generation_only = schedule == "generation_only"
    request_args = (
        {
            "type": tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY,
            "context_phase_params": tllme.ContextPhaseParams([7], 1, None, None, None, None),
        }
        if generation_only
        else {}
    )
    histories = []
    for request in _requests(
        drafter_reads_prompt=True, cp_size=cp_size, max_tokens=8, **request_args
    ):
        manager = SuffixAutomatonManager(SAConfig(max_seq_len=64, max_slots=1), max_num_requests=1)
        added = []
        monkeypatch.setattr(
            manager, "add_request", lambda request_id, tokens: added.append(list(tokens))
        )
        batch = ScheduledRequests()
        if generation_only:
            request.add_new_token(7, 0)  # received from the context server
            batch.generation_requests = [request]
        else:
            assert request.is_context_init_state and request.is_first_context_chunk
            batch.context_requests_last_chunk = [request]
        if path == "drafter":
            manager.prepare_resources(batch)
        else:
            preparer = SimpleNamespace(
                _config=SimpleNamespace(spec_config=SimpleNamespace(sa_config=object())),
                mapping=SimpleNamespace(is_last_pp_rank=lambda: True),
            )
            resources = SimpleNamespace(get_resource_manager=lambda kind: manager)
            DecoderInputPreparer._register_suffix_automaton_requests(preparer, batch, resources)
        histories.append(added)
    assert histories[0] == [[*PROMPT, 7] if generation_only else PROMPT]
    assert all(history == histories[0] for history in histories)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cp_size", [2, 4, 8], ids=["cp2", "cp4", "cp8_with_an_empty_rank"])
def test_disaggregated_helix_ranks_load_the_same_bad_word_tail(cp_size: int) -> None:
    """The one-model logit edits load a slot's bad-word tail from the request. Every rank
    loads it from the prompt tail merge_helix_requests keeps plus the context server's
    token, so every rank bans what the request without Helix bans."""
    vocab_size = 16
    # 6 blocks of 2 tokens: the slices differ, and over 8 ranks two hold none of the prompt.
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    item = RequestQueueItem(
        id=1,
        request=tllme.Request(
            input_token_ids=prompt, max_tokens=4, bad_words=[[10, 11, 12, 9], [5, 13]]
        ),
    )

    def loaded(request: LlmRequest) -> tuple[list[int], list[int]]:
        """The slot's tail and the tokens it bans after the context server's token 12."""
        request.add_new_token(12, 0)
        request.py_seq_slot = 0
        state = LogitEditState.create(slot_capacity=1, vocab_size=vocab_size, device="cpu")
        state.observe([request])
        logits = torch.zeros((1, vocab_size))
        no_drafts = torch.zeros((1, 0), dtype=torch.int64)
        logit_edits.apply_bad_words(
            logits, state, torch.tensor([0]), no_drafts, no_drafts.to(torch.bool)
        )
        return state.tail[0].tolist(), torch.nonzero(torch.isneginf(logits[0])).reshape(-1).tolist()

    (unsliced,) = merge_requests_to_llm_requests([item], exclude_last_generation_logits=False)
    expected = loaded(unsliced)
    assert expected[1] == [9]

    # The longest bad word reads the last three tokens.
    readable = expected[0][-3:]
    slices, tails = set(), set()
    for cp_rank in range(cp_size):
        (request,) = merge_helix_requests(
            [item],
            cp_rank=cp_rank,
            cp_size=cp_size,
            tokens_per_block=2,
            exclude_last_generation_logits=False,
        )
        slices.add(tuple(request.get_tokens(0)))
        tail, banned = loaded(request)
        assert tail[-3:] == readable
        assert banned == expected[1]
        tails.add(tuple(tail))
    # The empty ranks share one empty slice.
    assert len(slices) == min(cp_size, 6) + (cp_size > 6)
    assert len(tails) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cp_size, kv_cache_v2, max_draft_len, capacity",
    [(1, False, 3, 42), (2, True, 3, 42), (2, True, 5, 46)],
    ids=["no_helix", "helix_v2", "helix_v2_draft5"],
)
def test_spec_resource_manager_sizes_the_suffix_automaton_for_the_kv_cache_manager(
    monkeypatch: pytest.MonkeyPatch,
    cp_size: int,
    kv_cache_v2: bool,
    max_draft_len: int,
    capacity: int,
) -> None:
    """The SA drafter's manager holds max_seq_len tokens, which bound the whole sequence on
    KV cache manager V2, and the accepted tokens of the two steps the device runs before the
    host stops the request."""
    built = {}

    def manager(
        config: object, max_num_requests: int, max_seq_len: int, **kwargs: object
    ) -> SimpleNamespace:
        """Records the capacity instead of allocating native state."""
        built["max_seq_len"] = max_seq_len
        return SimpleNamespace()

    monkeypatch.setattr(spec_utils, "SuffixAutomatonManager", manager)
    monkeypatch.setattr(modeling_utils, "model_class_of", lambda model: None)
    cp_config = {"cp_type": CpType.HELIX} if cp_size > 1 else None
    model_engine = SimpleNamespace(
        spec_config=SADecodingConfig(max_draft_len=max_draft_len),
        model=SimpleNamespace(config=None),
        batch_size=1,
        max_seq_len=34,
        max_num_tokens=64,
        mapping=Mapping(world_size=cp_size, cp_size=cp_size, cp_config=cp_config),
    )
    kv_cache_manager = object.__new__(KVCacheManagerV2) if kv_cache_v2 else object()
    spec_utils.get_spec_resource_manager(model_engine, kv_cache_manager=kv_cache_manager)
    assert built["max_seq_len"] == capacity


@pytest.mark.cpu_only
def test_spec_resource_manager_rejects_the_suffix_automaton_on_helix_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On KV cache manager V1, max_seq_len bounds only a Helix rank's largest prompt slice
    plus the generated tokens, so the suffix automaton, which holds the whole history, is
    rejected at startup."""
    monkeypatch.setattr(spec_utils, "SuffixAutomatonManager", lambda *args, **kwargs: None)
    monkeypatch.setattr(modeling_utils, "model_class_of", lambda model: None)
    model_engine = SimpleNamespace(
        spec_config=SADecodingConfig(max_draft_len=3),
        model=SimpleNamespace(config=None),
        batch_size=1,
        max_seq_len=34,
        max_num_tokens=64,
        mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
    )
    with pytest.raises(ValueError, match="KV cache manager V1"):
        spec_utils.get_spec_resource_manager(model_engine, kv_cache_manager=object())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cp_type, transceiver, rejected",
    [("HELIX", "NIXL", True), ("HELIX", None, False), ("ULYSSES", "NIXL", False)],
    ids=["disaggregated_helix", "aggregated_helix", "disaggregated_ulysses"],
)
def test_disaggregated_helix_rejects_saving_hidden_states(
    tmp_path, cp_type: str, transceiver: str | None, rejected: bool
) -> None:
    """Saving hidden states writes each context request's tokens with its hidden states.
    A disaggregated Helix rank holds only its slice of both, so the server refuses it at
    startup."""
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, CpConfig, TorchLlmArgs

    def build() -> TorchLlmArgs:
        """The arguments of a CP2 server that saves hidden states."""
        return TorchLlmArgs(
            model=tmp_path,
            context_parallel_size=2,
            cp_config=CpConfig(cp_type=cp_type),
            speculative_config=SaveHiddenStatesDecodingConfig(output_directory=str(tmp_path)),
            cache_transceiver_config=CacheTransceiverConfig(backend=transceiver),
        )

    if rejected:
        with pytest.raises(ValueError, match="Saving hidden states is not supported"):
            build()
    else:
        build()


@pytest.mark.cpu_only
@CP_SIZES
def test_disaggregated_helix_ranks_budget_the_whole_prompt_on_arrival(cp_size: int) -> None:
    """KVCacheManagerV2 sizes its ledger blocks for the whole prompt under Helix, so the
    completion bound it checks on arrival counts the whole prompt on every rank."""
    ends = []
    for index, request in enumerate(
        _requests(
            cp_size=cp_size,
            max_tokens=4,
            type=tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=tllme.ContextPhaseParams([7], 1, None, None, None, None),
        )
    ):
        manager = SimpleNamespace(
            _disagg_completion_cap_blocks=100,
            _disagg_completion_pool_counts=True,
            max_seq_len=64,
            _has_cp_helix=index > 0,
            _disagg_completion_limit=lambda end: end,
        )
        manager._completion_prompt_len = lambda request, manager=manager: (
            KVCacheManagerV2._completion_prompt_len(manager, request)
        )
        ends.append(KVCacheManagerV2._disagg_completion_budget(manager, request))
    assert ends == [(len(PROMPT) + 4, 100)] * (cp_size + 1)


@pytest.mark.cpu_only
def test_every_suffix_automaton_manager_holds_the_history_a_rank_admits() -> None:
    """Mechanical guard: every SA manager get_spec_resource_manager builds goes through
    sa_max_seq_len(), which rejects Helix on KV cache manager V1 and adds the lookahead."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(spec_utils.get_spec_resource_manager)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "SuffixAutomatonManager"
    ]
    assert len(calls) == 5
    for call in calls:
        assert ast.unparse(call.args[2]) == "sa_max_seq_len()", ast.unparse(call)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config, reads",
    [
        (None, False),
        (NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2), True),
        (SADecodingConfig(max_draft_len=3), True),
        (AutoDecodingConfig(), True),
        (SaveHiddenStatesDecodingConfig(output_directory="/tmp/hidden_states"), True),
        (MTPDecodingConfig(num_nextn_predict_layers=1), False),
        (MTPDecodingConfig(num_nextn_predict_layers=1, sa_config=SAEnhancerConfig()), True),
        (
            UserProvidedDecodingConfig(
                max_draft_len=3,
                drafter=NGramDrafter(
                    NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
                    NGramPoolManager(
                        NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
                        max_num_requests=1,
                    ),
                ),
            ),
            False,
        ),
    ],
    ids=[
        "no_drafter",
        "ngram",
        "sa",
        "auto",
        "save_hidden_states",
        "mtp",
        "mtp_sa_enhancer",
        "user_provided_ngram",
    ],
)
def test_executor_keeps_the_whole_prompt_for_engine_readers(
    spec_config: object, reads: bool
) -> None:
    """On a Helix server the executor has merge_helix_requests keep the whole prompt for the
    watermark and for any built-in drafter that may read the prompt. A user-provided drafter
    is rejected there instead."""
    watermark = WatermarkConfig(key=42)
    executor = SimpleNamespace(
        dist=SimpleNamespace(cp_config={"cp_type": CpType.HELIX}),
        llm_args=SimpleNamespace(watermark_config=watermark, speculative_config=spec_config),
    )
    assert PyExecutor._helix_prompt_readers(executor) == {
        "watermark_config": watermark,
        "drafter_reads_prompt": reads,
    }
    # Without Helix every rank holds the whole prompt.
    executor.dist.cp_config = {"cp_type": CpType.ULYSSES}
    assert PyExecutor._helix_prompt_readers(executor) == {}
