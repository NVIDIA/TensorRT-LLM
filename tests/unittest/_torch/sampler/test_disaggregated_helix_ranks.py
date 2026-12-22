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
import re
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
    """The request without Helix, then its parent on every CP rank.

    The request is generation-only, the only type a disaggregated Helix generation server
    admits, and its first token from the context server is 7.
    """
    request_args.setdefault("type", tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY)
    request_args.setdefault(
        "context_phase_params", tllme.ContextPhaseParams([7], 1, None, None, None, None)
    )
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


# 80 tokens, more than the local limit below. Their first context, 7 8 9, recurs only after them.
LONG_PROMPT = [7, 8, 9, *range(100, 177)]


def _sampler_watermark(
    config: WatermarkConfig, mapping: Mapping, max_seq_len: int, monkeypatch: pytest.MonkeyPatch
) -> WatermarkHandler:
    """The watermark state instantiate_sampler gives a disaggregated rank, on the CPU."""
    from tensorrt_llm._torch.pyexecutor import _util

    built: dict[str, TorchSampler.Args] = {}

    class Recorder:
        """Records the arguments in place of building the device state."""

        Args = TorchSampler.Args

        def __init__(self, args: TorchSampler.Args) -> None:
            built["args"] = args

    monkeypatch.setattr(_util, "TorchSampler", Recorder)
    llm_args = SimpleNamespace(
        sampler_force_async_worker=False,
        disable_overlap_scheduler=True,
        enable_speculative_beam_history_d2h=False,
        watermark_config=config,
        cache_transceiver_config=SimpleNamespace(backend="NIXL"),
        load_format=None,
    )
    engine = SimpleNamespace(max_seq_len=max_seq_len, spec_config=None)
    _util.instantiate_sampler(
        engine,
        llm_args,
        mapping,
        max_batch_size=2,
        max_beam_width=1,
        speculative_config=None,
        max_num_sequences=2,
    )
    return TorchSampler.create_watermark_handler(built["args"], device="cpu")


def _spec_watermark(
    config: WatermarkConfig, mapping: Mapping, max_seq_len: int, monkeypatch: pytest.MonkeyPatch
) -> WatermarkHandler:
    """The watermark state create_spec_metadata gives a disaggregated rank, on the CPU."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import create_spec_metadata

    monkeypatch.setattr(
        spec_utils, "_build_spec_metadata", lambda *args, **kwargs: SimpleNamespace()
    )
    runner_config = SimpleNamespace(
        spec_config=MTPDecodingConfig(num_nextn_predict_layers=1),
        max_batch_size=2,
        max_num_tokens=8,
        max_seq_len=max_seq_len,
        num_seq_slots=2,
        cuda_graph_config=None,
        watermark_config=config,
        is_disagg=True,
        samples_from_vocab_shards=False,
    )
    state = create_spec_metadata(runner_config, None, None, mapping).watermark
    state.prepare(
        num_slots=2,
        max_num_requests=2,
        max_draft_len=1,
        use_rejection_sampling=False,
        device="cpu",
    )
    return state.handler


@pytest.mark.cpu_only
@CP_SIZES
@pytest.mark.parametrize("deduplicate_contexts", ["single_turn", "all"])
@pytest.mark.parametrize(
    "factory, prompt",
    [
        (_sampler_watermark, PROMPT),
        (_sampler_watermark, LONG_PROMPT),
        (_spec_watermark, PROMPT),
    ],
    ids=[
        "sampler-within_the_local_limit",
        "sampler-beyond_the_local_limit",
        "spec-within_the_whole_sequence_limit",
    ],
)
def test_disaggregated_helix_ranks_seed_the_watermark_from_the_whole_prompt(
    factory: object,
    prompt: list[int],
    deduplicate_contexts: str,
    cp_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watermark context and the repeated contexts it skips start from the whole
    prompt merge_helix_requests keeps, on every rank, as the sampler and the speculative
    metadata build its state. Without speculation on KV cache manager V1, a whole sequence
    can exceed the server's max_seq_len, and the sampler's repeat history covers it. Each
    rank keys the same positions as an unsharded worker large enough for the sequence."""
    config = WatermarkConfig(
        key=42,
        algorithm="gumbel_dual_key",
        alpha=0.5,
        context_width=3,
        deduplicate_contexts=deduplicate_contexts,
    )
    # The generation server's: V1 bounds each rank's slice by it, V2, the only manager
    # speculation runs on there, the whole sequence.
    max_seq_len = 32
    mapping = Mapping(world_size=cp_size, cp_size=cp_size, cp_config={"cp_type": CpType.HELIX})
    sampling = SamplingParams(temperature=1.0, seed=5)
    slots, enabled = torch.tensor([1]), torch.tensor([True])
    results = []
    for index, request in enumerate(
        _requests(
            watermark_config=config,
            prompt=prompt,
            cp_size=cp_size,
            max_tokens=8,
            sampling_config=sampling._get_sampling_config(),
        )
    ):
        request.add_new_token(7, 0)  # received from the context server
        request.py_seq_slot = 1
        if index == 0:
            handler = WatermarkHandler(
                config, max_num_sequences=2, max_seq_len=1 << 10, device="cpu"
            )
        else:
            handler = factory(config, mapping, max_seq_len, monkeypatch)
        handler.observe([request])
        assert handler.is_enabled(1)
        count = handler._count[1].item()
        # The seed each position is keyed with, and whether it takes the keyed draw: the
        # context after 7 8 9 is a repeat.
        active = []
        for token in (8, 9, 5):
            rows = handler.plan_reference(slots, enabled)
            active.append((rows.seeds[0].tolist(), rows.active[0].tolist()))
            handler.commit_reference(rows, torch.tensor([token]))
        results.append((count, active))
    assert results[0][0] > 0  # the prompt holds contexts to skip
    if deduplicate_contexts == "all" and prompt is LONG_PROMPT:
        assert results[0][1][-1][1] == [False]
    assert all(result == results[0] for result in results)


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
def test_disaggregated_helix_ranks_build_the_suffix_automaton_from_the_whole_prompt(
    path: str, cp_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The suffix automaton is built from the whole prompt merge_helix_requests keeps,
    on every rank: by the SA drafter and by the SA enhancer of another speculative mode."""
    histories = []
    for request in _requests(
        drafter_reads_prompt=True,
        cp_size=cp_size,
        max_tokens=8,
    ):
        manager = SuffixAutomatonManager(SAConfig(max_seq_len=64, max_slots=1), max_num_requests=1)
        added = []
        monkeypatch.setattr(
            manager, "add_request", lambda request_id, tokens: added.append(list(tokens))
        )
        batch = ScheduledRequests()
        request.add_new_token(7, 0)  # received from the context server
        batch.generation_requests = [request]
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
    assert histories[0] == [[*PROMPT, 7]]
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
            input_token_ids=prompt,
            max_tokens=4,
            bad_words=[[10, 11, 12, 9], [5, 13]],
            type=tllme.RequestType.REQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=tllme.ContextPhaseParams([12], 1, None, None, None, None),
        ),
    )

    def loaded(request: LlmRequest) -> tuple[list[int], list[int]]:
        """The slot's tail and the tokens it bans after the context server's token 12."""
        request.add_new_token(12, 0)
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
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


# Every speculative mode rewinds the draft tokens a step rejects.
_SPECULATIVE_MODES = {
    "sa": lambda: SADecodingConfig(max_draft_len=3),
    "ngram": lambda: NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
    "mtp": lambda: MTPDecodingConfig(num_nextn_predict_layers=1),
    "mtp_with_sa_enhancer": lambda: MTPDecodingConfig(
        num_nextn_predict_layers=1, sa_config=SAEnhancerConfig()
    ),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", list(_SPECULATIVE_MODES))
def test_spec_resource_manager_rejects_speculation_on_helix_v1(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On KV cache manager V1 a Helix rank that holds no KV for a decode step allocates
    nothing for it, yet rewinds the draft tokens the step rejects, so every speculative
    mode is rejected at startup."""
    monkeypatch.setattr(modeling_utils, "model_class_of", lambda model: None)
    model_engine = SimpleNamespace(
        spec_config=_SPECULATIVE_MODES[mode](),
        model=SimpleNamespace(config=None),
        batch_size=1,
        max_seq_len=34,
        max_num_tokens=64,
        mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
    )
    with pytest.raises(ValueError, match="KV cache manager V1"):
        spec_utils.get_spec_resource_manager(model_engine, kv_cache_manager=object())


# Each feature reads the prompt of a request, which a disaggregated Helix rank holds only a slice of.
_PROMPT_READERS = {
    "save_hidden_states": "Saving hidden states",
    "routed_experts": "Routed-expert capture",
    "block_reuse": "KV cache block reuse",
    "kv_connector": "A KV cache connector",
    "v1_eviction": "Evicting requests on KV cache manager V1",
    "v1_speculation": "Speculative decoding on KV cache manager V1",
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("feature", list(_PROMPT_READERS))
@pytest.mark.parametrize(
    "cp_size, cp_type, transceiver, rejected",
    [
        (2, "HELIX", {"backend": "NIXL"}, True),
        (1, "HELIX", {"backend": "NIXL"}, False),
        (2, "HELIX", {"backend": None}, False),
        (2, "HELIX", None, False),
        (2, "ULYSSES", {"backend": "NIXL"}, False),
    ],
    ids=[
        "disaggregated_helix",
        "helix_cp1",
        "aggregated_helix",
        "no_transceiver_config",
        "disaggregated_ulysses",
    ],
)
def test_disaggregated_helix_refuses_prompt_readers_at_startup(
    tmp_path,
    feature: str,
    cp_size: int,
    cp_type: str,
    transceiver: dict[str, str | None] | None,
    rejected: bool,
) -> None:
    """A disaggregated Helix server refuses at startup every feature that reads the prompt of a
    request in a way a rank cannot rebuild from its slice, and only such a server does."""
    from tensorrt_llm.llmapi.llm_args import (
        CacheTransceiverConfig,
        CpConfig,
        KvCacheConfig,
        KvCacheConnectorConfig,
        SchedulerConfig,
        TorchLlmArgs,
    )

    args: dict[str, object] = {"kv_cache_config": KvCacheConfig(enable_block_reuse=False)}
    if feature == "save_hidden_states":
        args["speculative_config"] = SaveHiddenStatesDecodingConfig(output_directory=str(tmp_path))
    elif feature == "routed_experts":
        args["enable_return_routed_experts"] = True
    elif feature == "block_reuse":
        args["kv_cache_config"] = KvCacheConfig(enable_block_reuse=True)
    elif feature == "v1_eviction":
        # V1 evicts a running request back to the prefill of what the rank holds.
        args["kv_cache_config"] = KvCacheConfig(
            enable_block_reuse=False, use_kv_cache_manager_v2=False
        )
        args["scheduler_config"] = SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION")
    elif feature == "v1_speculation":
        # A rank that holds no KV for a decode step still rewinds the drafts it rejects.
        args["kv_cache_config"] = KvCacheConfig(
            enable_block_reuse=False, use_kv_cache_manager_v2=False
        )
        args["speculative_config"] = NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)
    else:
        args["kv_connector_config"] = KvCacheConnectorConfig(
            connector_module="connector",
            connector_scheduler_class="Scheduler",
            connector_worker_class="Worker",
        )
    if transceiver is not None:
        args["cache_transceiver_config"] = CacheTransceiverConfig(**transceiver)

    def build() -> TorchLlmArgs:
        """The arguments of the server with the feature enabled."""
        return TorchLlmArgs(
            model=tmp_path,
            context_parallel_size=cp_size,
            cp_config=CpConfig(cp_type=cp_type),
            **args,
        )

    if rejected:
        with pytest.raises(ValueError, match=f"{_PROMPT_READERS[feature]} .* is not supported"):
            build()
    else:
        build()


@pytest.mark.cpu_only
@pytest.mark.parametrize("feature", ["v1_eviction", "v1_speculation"])
def test_disaggregated_helix_refuses_v1_features_once_auto_resolves_to_v1(
    tmp_path, feature: str
) -> None:
    """With the KV cache manager left to "auto", the arguments of a disaggregated Helix server
    cannot tell V1 apart, so resource creation refuses what V1 cannot serve there once "auto"
    resolves to V1."""
    from tensorrt_llm._torch.pyexecutor import _util
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm.llmapi.llm_args import (
        CacheTransceiverConfig,
        CpConfig,
        KvCacheConfig,
        SchedulerConfig,
        TorchLlmArgs,
    )

    feature_args: dict[str, object] = (
        {"scheduler_config": SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION")}
        if feature == "v1_eviction"
        else {"speculative_config": NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)}
    )
    args = TorchLlmArgs(
        model=tmp_path,
        context_parallel_size=2,
        cp_config=CpConfig(cp_type="HELIX"),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
        **feature_args,
    )
    mapping = Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX})
    v1_manager = SimpleNamespace()  # what "auto" resolved to: not a KVCacheManagerV2
    with pytest.raises(ValueError, match=f"{_PROMPT_READERS[feature]} .* is not supported"):
        if feature == "v1_eviction":
            _util.create_py_executor_resources(
                dist=None,
                resources={ResourceManagerType.KV_CACHE_MANAGER: v1_manager},
                mapping=mapping,
                llm_args=args,
                ctx_chunk_config=None,
                model_engine=SimpleNamespace(),
                max_seq_len=34,
                max_batch_size=1,
                max_num_tokens=64,
                scheduler_config=args.scheduler_config,
                cache_transceiver_config=args.cache_transceiver_config,
                max_num_sequences=2,
            )
        else:
            model_engine = SimpleNamespace(
                spec_config=args.speculative_config,
                model=SimpleNamespace(config=None),
                batch_size=1,
                max_seq_len=34,
                max_num_tokens=64,
                mapping=mapping,
            )
            spec_utils.get_spec_resource_manager(model_engine, kv_cache_manager=v1_manager)


# Each setting turns speculation off within a request, after which a Helix rank places the next
# token by its decode steps alone and skips the draft tokens it accepted.
_SPECULATION_SWITCHES = {
    "max_concurrency": {"max_concurrency": 1},
    "draft_len_schedule": {"draft_len_schedule": {4: 3, 8: 0}},
    "acceptance_rate_threshold": {
        "acceptance_rate_window_size": 4,
        "acceptance_rate_threshold": 0.5,
    },
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("switch", list(_SPECULATION_SWITCHES))
@pytest.mark.parametrize(
    "transceiver, rejected",
    [({"backend": "NIXL"}, True), ({"backend": None}, False)],
    ids=["disaggregated_helix", "aggregated_helix"],
)
def test_disaggregated_helix_refuses_speculation_switches_at_startup(
    tmp_path, switch: str, transceiver: dict[str, str | None], rejected: bool
) -> None:
    """A disaggregated Helix server refuses at startup every setting that turns speculation off
    within a request. The acceptance-rate gate counts only with a window."""
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, CpConfig, TorchLlmArgs

    def build(**switch_args: object) -> TorchLlmArgs:
        """The arguments of a CP2 Helix server that drafts n-grams with the switch."""
        return TorchLlmArgs(
            model=tmp_path,
            context_parallel_size=2,
            cp_config=CpConfig(cp_type="HELIX"),
            cache_transceiver_config=CacheTransceiverConfig(**transceiver),
            speculative_config=NGramDecodingConfig(
                max_draft_len=3, max_matching_ngram_size=2, **switch_args
            ),
        )

    if rejected:
        with pytest.raises(ValueError, match=f"speculative_config.{switch} is not supported"):
            build(**_SPECULATION_SWITCHES[switch])
    else:
        build(**_SPECULATION_SWITCHES[switch])
    build(acceptance_rate_window_size=0, acceptance_rate_threshold=0.5)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cap_concurrency", [True, False])
def test_auto_speculation_caps_concurrency_only_when_asked(cap_concurrency: bool) -> None:
    """AUTO turns speculation off above a batch size, except on a disaggregated Helix server,
    where the executor asks it not to."""
    from tensorrt_llm._torch.speculative import suggest_spec_config

    config = suggest_spec_config(8, cap_concurrency=cap_concurrency)
    assert (config.max_concurrency is not None) is cap_concurrency
    assert (config.draft_len_schedule is not None) is cap_concurrency


# KV cache options whose validators need block reuse, with the field the refusal names.
_REUSE_OPTIONS = {
    "swa_endpoint_rewind_tokens": (
        {"block_reuse_config": {"swa_endpoint_rewind_tokens": 32}},
        "block_reuse_config.swa_endpoint_rewind_tokens",
    ),
    "enable_branch_snapshot": (
        {"block_reuse_config": {"enable_branch_snapshot": True}},
        "block_reuse_config.enable_branch_snapshot",
    ),
    "mamba_branch_snapshot": (
        {"mamba_state_config": {"enable_branch_snapshot": True}},
        "block_reuse_config.enable_branch_snapshot",
    ),
    "disk_keep_copy_after_restore": (
        {"disk_io_threads": 1, "disk_keep_copy_after_restore": True},
        "disk_keep_copy_after_restore",
    ),
    "disk_write_through": (
        {"disk_io_threads": 1, "disk_write_through": True},
        "disk_write_through",
    ),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("option", [None, *_REUSE_OPTIONS])
@pytest.mark.parametrize("reuse", [None, False], ids=["reuse_unset", "reuse_off"])
@pytest.mark.parametrize(
    "transceiver",
    [{"backend": "NIXL"}, {"backend": None}],
    ids=["disaggregated_helix", "aggregated_helix"],
)
def test_disaggregated_helix_turns_off_default_block_reuse(
    tmp_path, transceiver: dict[str, str | None], reuse: bool | None, option: str | None
) -> None:
    """A disaggregated Helix server turns off block reuse that the deployment leaves to its
    default, unless the deployment set an option that needs reuse, which it refuses then. The
    configuration it returns passes validation again."""
    from tensorrt_llm.llmapi.llm_args import (
        CacheTransceiverConfig,
        CpConfig,
        KvCacheConfig,
        TorchLlmArgs,
    )

    kv_cache = {} if reuse is None else {"enable_block_reuse": reuse}
    settings, name = _REUSE_OPTIONS[option] if option is not None else ({}, "")
    kv_cache.update(settings)
    if "disk_io_threads" in settings:
        kv_cache.update(disk_cache_size=1 << 20, disk_cache_path=str(tmp_path))

    def build() -> TorchLlmArgs:
        return TorchLlmArgs(
            model=tmp_path,
            context_parallel_size=2,
            cp_config=CpConfig(cp_type="HELIX"),
            cache_transceiver_config=CacheTransceiverConfig(**transceiver),
            kv_cache_config=KvCacheConfig(**kv_cache),
        )

    disaggregated = transceiver["backend"] is not None
    if reuse is False and option in ("swa_endpoint_rewind_tokens", "enable_branch_snapshot"):
        # Their own validators refuse reuse turned off on every server.
        with pytest.raises(ValueError, match="requires kv_cache_config.enable_block_reuse=True"):
            build()
        return
    if disaggregated and reuse is None and option is not None:
        with pytest.raises(
            ValueError, match=rf"kv_cache_config\.{re.escape(name)} is not supported"
        ):
            build()
        return
    args = build()
    assert args.kv_cache_config.enable_block_reuse is (reuse is None and not disaggregated)
    KvCacheConfig.model_validate(args.kv_cache_config.model_dump())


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
@CP_SIZES
def test_disaggregated_helix_ranks_agree_on_the_v1_arrival_budget(cp_size: int) -> None:
    """KVCacheManagerV1 checks on arrival that a request fits its pool to completion. Every CP
    rank budgets the largest slice, so the ranks admit or reject a request alike."""
    from tensorrt_llm._torch.pyexecutor.request_utils import helix_max_slice_len
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, KVCacheManager

    budgets = []
    for request in _requests(
        cp_size=cp_size,
        max_tokens=4,
    )[1:]:
        manager = SimpleNamespace(
            kv_block_budget_applies=lambda: True,
            kv_cache_type=CacheTypeCpp.SELF,
            num_extra_kv_tokens=0,
            _kv_reserve_draft_tokens=0,
            tokens_per_block=2,
            blocks_in_primary_pool=100,
            mapping=Mapping(
                world_size=cp_size, cp_size=cp_size, cp_config={"cp_type": CpType.HELIX}
            ),
            get_num_kv_blocks=lambda num_tokens: -(-num_tokens // 2),
        )
        manager._num_blocks_to_completion = lambda *args, manager=manager: (
            KVCacheManager._num_blocks_to_completion(manager, *args)
        )
        budgets.append(KVCacheManager.get_request_kv_block_budget(manager, request))
    largest = helix_max_slice_len(len(PROMPT), cp_size, 2)
    assert budgets == [(largest // 2 + -(-(largest % 2 + 4) // 2), 100)] * cp_size


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_disagg", [True, False], ids=["disaggregated", "aggregated"])
def test_disaggregated_helix_refuses_v1_hybrid_cache_managers(is_disagg: bool) -> None:
    """The V1-family hybrid Mamba managers index recurrent state by the prompt a rank holds,
    which on a disaggregated Helix rank is only a slice of it."""
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig

    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["KimiLinearForCausalLM"],
            model_type="kimi_linear",
            linear_attn_config={"full_attn_layers": [2]},
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        ),
        sparse_attention_config=None,
        quant_config=QuantConfig(),
        attn_backend="TRTLLM",
        get_num_mamba_layers=lambda: 2,
        mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
        spec_config=None,
    )

    def resolve() -> type:
        """The KV cache manager class of the hybrid model on KV cache manager V1."""
        return get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(use_kv_cache_manager_v2=False, enable_block_reuse=False),
            is_disagg=is_disagg,
        )

    if is_disagg:
        with pytest.raises(ValueError, match="Disaggregated Helix with a hybrid"):
            resolve()
    else:
        resolve()


@pytest.mark.cpu_only
def test_helix_refuses_kv_cache_compression() -> None:
    """TriAttention evicts by the prompt length a rank holds, so KV cache compression refuses
    Helix, aggregated or disaggregated."""
    from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TriAttentionKvCacheCompressionConfig

    with pytest.raises(ValueError, match="does not support HELIX"):
        create_kv_cache_compression_manager(
            TriAttentionKvCacheCompressionConfig(calibration_path="/calib/test.pt"),
            model_engine=SimpleNamespace(
                mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX})
            ),
            kv_cache_config=KvCacheConfig(),
        )


@pytest.mark.cpu_only
def test_every_suffix_automaton_manager_holds_the_history_a_rank_admits() -> None:
    """Mechanical guard: every SA manager get_spec_resource_manager builds goes through
    sa_max_seq_len(), which adds the lookahead."""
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
