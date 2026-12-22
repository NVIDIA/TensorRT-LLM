# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from _torch.pyexecutor.executor_test_utils import make_partial_executor
from _torch.pyexecutor.multimodal_utils import (
    bare_mm_item_scheduler,
    make_llm_request,
    make_mm_request,
    record_output,
)
from torch.multiprocessing.reductions import StorageWeakRef

from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    EncoderGroup,
    MultimodalEncoderContractError,
    MultimodalModelMixin,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _settle_context_cursor,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    MultimodalEncoderRequestError,
    MultimodalEncoderRequestState,
    executor_request_to_llm_request,
    get_mm_items_for_chunk,
    get_multimodal_encoder_token_lengths,
    initialize_multimodal_encoder_request,
    is_mm_context_chunk_ready,
    is_multimodal_encoder_ready,
    release_consumed_mm_items,
)
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    MultimodalEagerEncoderScheduler,
    MultimodalScheduler,
    ScheduledRequests,
    SchedulerOutput,
    SimpleScheduler,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.executor import ContextPhaseParams, FinishReason, Request, RequestType
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalEncoderProgress,
    MultimodalItemMetadata,
    MultimodalParams,
    strip_mm_encoder_inputs,
)
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    MultimodalEncoderSchedulingPolicy,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


class _CapacityScheduler:
    def schedule_request(self, requests):
        return list(requests), [], []


def test_multimodal_request_aliases_share_one_aggregate():
    request = make_mm_request(1, [4, 8])
    params = request.py_multimodal_params
    assert request.py_multimodal_data is params.multimodal_data
    assert request.py_mm_encoder_state is params.encoder_state
    event = object()
    request.py_mm_encoder_event = event
    assert params.encoder_event is event
    params.encoder_event = None
    assert request.py_mm_encoder_event is None
    replacement = dict(request.py_multimodal_data)
    request.py_multimodal_data = replacement
    assert params.multimodal_data is replacement
    assert request.py_mm_encoder_state is params.encoder_state
    assert params.encoder_state is not None
    assert params.multimodal_runtime is None
    assert all(
        name not in request.__dict__
        for name in (
            "py_multimodal_data",
            "py_mm_encoder_state",
            "py_mm_encoder_event",
        )
    )


def test_text_requests_do_not_allocate_multimodal_params():
    request = make_llm_request(1)
    request.py_mm_encoder_state = None
    request.py_mm_encoder_event = None
    request.py_multimodal_data = None
    assert request.py_multimodal_params is None


def test_generic_metadata_does_not_enable_item_scheduling():
    metadata = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[1])
    request = make_llm_request(
        1,
        {
            "image": {"pixel_values": torch.zeros(1, 2)},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        },
    )
    assert request.py_mm_encoder_state is None
    assert get_multimodal_encoder_token_lengths(request) is None
    with pytest.raises(ValueError, match="when item-level encoder scheduling is enabled"):
        initialize_multimodal_encoder_request(request, 32)
    request.py_multimodal_data["multimodal_embedding"] = torch.zeros(1, 2)
    initialize_multimodal_encoder_request(request, 32)
    assert request.py_multimodal_params.encoder_state is None


def test_child_creation_cannot_duplicate_admitted_cache_ownership():
    request = make_mm_request(1, [4])
    with pytest.raises(RuntimeError, match="before MM encoder admission"):
        request.create_child_request(2)


def test_cleanup_releases_duplicate_references_and_drops_state_and_event():
    request = make_mm_request(1, [4, 4])
    state = request.py_mm_encoder_state
    cache_key = ("same", 0)
    state.set_item_cache_key(0, cache_key, ready=True)
    state.set_item_cache_key(1, cache_key, ready=True)
    request.py_mm_encoder_event = object()
    request.py_multimodal_params.multimodal_input = object()
    cache = Mock()
    executor = make_partial_executor(model_engine=SimpleNamespace(mm_encoder_cache=cache))
    executor._release_multimodal_resources(request)
    executor._release_multimodal_resources(request)
    assert cache.release.call_args_list == [((cache_key,),), ((cache_key,),)]
    assert state.item_cache_keys == [None, None]
    assert request.py_multimodal_params.encoder_state is None
    assert request.py_multimodal_params.encoder_event is None
    assert request.py_multimodal_params.multimodal_input is None


class _RejectMultimodalCapacityScheduler:
    def schedule_request(self, requests):
        fitting = [request for request in requests if request.py_mm_encoder_state is None]
        return fitting, [], []


class _MicroBatchScheduler:
    def __init__(self, *, chunk_size=None):
        self.chunk_size = chunk_size

    def schedule(self, requests, inflight_request_ids):
        del inflight_request_ids
        for request in requests:
            request.context_chunk_size = min(
                request.context_remaining_length,
                self.chunk_size or request.context_remaining_length,
            )
        return [], list(requests), []


class _BaseScheduler(SimpleScheduler):
    def __init__(self, *, chunk_size=None):
        self.capacity_scheduler = _CapacityScheduler()
        self.micro_batch_scheduler = _MicroBatchScheduler(chunk_size=chunk_size)

    def schedule_request(self, requests, inflight_request_ids):
        fitting, disagg, paused = self.capacity_scheduler.schedule_request(requests)
        encoder, context, generation = self.micro_batch_scheduler.schedule(
            fitting, inflight_request_ids
        )
        return SchedulerOutput(encoder, context, generation, paused, disagg, len(fitting))

    def can_schedule(self, requests):
        return bool(requests)


def _item_cache_keys(request):
    state = request.py_mm_encoder_state
    return [("test_mm", request.request_id, item_idx) for item_idx in range(state.num_items)]


def _scheduler(
    *,
    max_batch_size,
    max_num_tokens,
    cache_capacity=1 << 20,
    base_scheduler=None,
    scheduler_cls=MultimodalScheduler,
    context_chunk_unit_size=None,
):
    scheduler = base_scheduler or _BaseScheduler()
    return scheduler_cls(
        scheduler,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        encoder_cache=TensorLRUCache(cache_capacity),
        get_item_cache_keys=_item_cache_keys,
        bytes_per_encoder_embedding=4,
        retain_cache_entries=False,
        context_chunk_unit_size=context_chunk_unit_size,
    )


@pytest.mark.parametrize("use_v2", [False, True], ids=["v1", "v2"])
@pytest.mark.parametrize("chunked", [False, True], ids=["whole", "chunked"])
@pytest.mark.parametrize("eager", [False, True], ids=["default", "eager"])
def test_executor_factory_enables_chunk_item_scheduling_only_for_v2(
    use_v2, chunked, eager, monkeypatch
):
    from tensorrt_llm._torch.pyexecutor import _util

    mapping = Mapping()
    manager = Mock(spec=KVCacheManagerV2 if use_v2 else KVCacheManager)
    manager.impl = Mock()
    base = _BaseScheduler(chunk_size=4)
    for name in ("KVCacheV2Scheduler", "SimpleScheduler", "SimpleUnifiedScheduler"):
        monkeypatch.setattr(_util, name, Mock(return_value=base))
    monkeypatch.setattr(_util, "BindCapacityScheduler", Mock())
    monkeypatch.setattr(_util, "BindMicroBatchScheduler", Mock())
    monkeypatch.setattr(_util, "create_kv_cache_transceiver", Mock(return_value=None))
    executor_cls = Mock()
    monkeypatch.setattr(_util, "PyExecutor", executor_cls)
    engine = SimpleNamespace(
        spec_config=None,
        mapping=mapping,
        mm_encoder_item_scheduling_enabled=True,
        mm_encoder_cache=TensorLRUCache(8),
        encoder_batch_size=2,
        encoder_max_num_tokens=8,
        bytes_per_mm_encoder_embedding=4,
        get_mm_encoder_item_cache_keys=_item_cache_keys,
        model=SimpleNamespace(
            encoder_cache_active=False,
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(),
                is_encoder_decoder=False,
                extra_attrs={"encoder_batch_size": 2, "encoder_max_num_tokens": 4},
            ),
        ),
    )
    args = TorchLlmArgs(
        model="/tmp/dummy_mm_chunk_model",
        skip_tokenizer_init=True,
        disable_overlap_scheduler=True,
        scheduler_config={},
        multimodal_config={
            "encoder_scheduling_policy": (
                MultimodalEncoderSchedulingPolicy.EAGER
                if eager
                else MultimodalEncoderSchedulingPolicy.DEFAULT
            ),
        },
    )
    _util.create_py_executor_instance(
        dist=Mock(),
        resources={ResourceManagerType.KV_CACHE_MANAGER: manager},
        mapping=mapping,
        llm_args=args,
        scheduler_config=args.scheduler_config,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 4) if chunked else None,
        model_engine=engine,
        start_worker=False,
        sampler=Mock(),
        drafter=None,
        max_seq_len=128,
        max_batch_size=8,
        max_beam_width=1,
        max_num_tokens=8,
    )
    scheduler = executor_cls.call_args.args[1]
    assert scheduler.context_chunk_unit_size == (4 if use_v2 and chunked else None)
    request = make_mm_request(1, [4, 4], prompt_len=9)
    mask = torch.zeros(9, dtype=torch.int64)
    mask[[1, 5]] = 1
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == ([request] if use_v2 and chunked else [])


@pytest.mark.parametrize("use_v2", [False, True], ids=["v1", "v2"])
def test_executor_releases_consumed_encoder_outputs_per_chunk_only_for_v2(use_v2):
    request = make_mm_request(1, [4, 4], interleaved=True)
    cache = TensorLRUCache(8)
    state = request.py_mm_encoder_state
    cache_keys = _item_cache_keys(request)
    for item_idx, cache_key in enumerate(cache_keys):
        cache.acquire(cache_key, 4, retain_after_release=False)
        cache.commit(cache_key, torch.ones(1))
        state.set_item_cache_key(item_idx, cache_key, ready=True)
    request.context_chunk_size = 2
    executor = make_partial_executor(
        _is_kv_manager_v2=use_v2,
        model_engine=SimpleNamespace(mm_encoder_cache=cache),
    )

    executor._update_request_states_tp(SimpleNamespace(context_requests=[request]))

    assert request.context_current_position == 2
    assert state.item_cache_keys == ([None, cache_keys[1]] if use_v2 else cache_keys)
    assert cache.stats().in_use_bytes == (4 if use_v2 else 8)


def test_mm_encoder_token_lengths_distinguishes_missing_and_invalid_data():
    request = make_llm_request(1)

    assert get_multimodal_encoder_token_lengths(request) is None

    with pytest.raises(TypeError, match="multimodal_data must be a dict"):
        request.py_multimodal_data = []
        get_multimodal_encoder_token_lengths(request)


def test_mm_encoder_readiness_is_derived_from_item_state():
    request = make_mm_request(1, [4, 4])
    assert request.py_mm_encoder_state.progress is MultimodalEncoderProgress.PENDING
    assert not is_multimodal_encoder_ready(request)

    record_output(request.py_mm_encoder_state, 0)
    assert request.py_mm_encoder_state.progress is MultimodalEncoderProgress.PARTIAL
    assert not is_multimodal_encoder_ready(request)

    record_output(request.py_mm_encoder_state, 1)
    assert is_multimodal_encoder_ready(request)

    # A precomputed-embedding request never gets item state in the first
    # place (initialize skips it), and post-prefill strip drops the state:
    # both report ready through the state-absence branch.
    request.py_mm_encoder_state = None
    assert is_multimodal_encoder_ready(request)


def test_item_scheduling_rejects_raw_payload_without_item_metadata():
    request = make_llm_request(
        1,
        multimodal_data={"image": {"pixel_values": torch.empty(1, 1)}},
    )

    with pytest.raises(ValueError, match="requires multimodal_encoder_item_metadata"):
        initialize_multimodal_encoder_request(request, max_num_tokens=8)


def test_multimodal_scheduler_keeps_items_atomic_and_backfills_requests():
    scheduler = _scheduler(max_batch_size=2, max_num_tokens=10)
    first = make_mm_request(1, [7, 7])
    second = make_mm_request(2, [3])

    output = scheduler.schedule_request([first, second], set())

    assert output.scheduled_mm_encoder_items == {1: [0], 2: [0]}
    assert output.context_requests == [second]


def test_multimodal_scheduler_encodes_shared_cache_key_once():
    cache = TensorLRUCache(8)
    scheduler = MultimodalScheduler(
        _BaseScheduler(),
        max_batch_size=2,
        max_num_tokens=8,
        encoder_cache=cache,
        get_item_cache_keys=lambda _request: [("stable", 0)],
        bytes_per_encoder_embedding=4,
        retain_cache_entries=True,
    )
    first = make_mm_request(1, [4])
    second = make_mm_request(2, [4])

    output = scheduler.schedule_request([first, second], set())

    assert output.scheduled_mm_encoder_items == {first.request_id: [0]}
    assert output.context_requests == [first, second]
    assert first.py_mm_encoder_state.item_cache_keys == second.py_mm_encoder_state.item_cache_keys
    assert cache.stats().inflight_deduplications == 1


def test_scheduler_defers_items_beyond_output_byte_budget():
    # Budget hosts exactly one 1-row item (4 bytes): the second request's
    # item must wait even though the token budget would admit it
    # (allocate-before-compute).
    scheduler = _scheduler(max_batch_size=8, max_num_tokens=1 << 20, cache_capacity=4)
    first = make_mm_request(1, [3])
    second = make_mm_request(2, [3])

    output = scheduler.schedule_request([first, second], set())

    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == [first]


def test_referenced_outputs_block_new_admissions_until_explicit_release():
    scheduler = _scheduler(max_batch_size=8, max_num_tokens=1 << 20, cache_capacity=4)
    holder = make_mm_request(1, [3])
    newcomer = make_mm_request(2, [3])

    first_output = scheduler.schedule_request([holder], set())
    assert first_output.scheduled_mm_encoder_items == {1: [0]}
    holder_cache_key = holder.py_mm_encoder_state.item_cache_keys[0]
    assert holder_cache_key is not None
    scheduler.encoder_cache.commit(holder_cache_key, torch.ones(1, dtype=torch.float32))
    holder.py_mm_encoder_state.mark_cache_key_ready(holder_cache_key)

    output = scheduler.schedule_request([holder, newcomer], set())
    assert output.scheduled_mm_encoder_items is None

    drained = holder.py_mm_encoder_state.pop_all_cache_keys()
    assert drained == [holder_cache_key]
    scheduler.encoder_cache.release(holder_cache_key)
    assert scheduler.encoder_cache.get(holder_cache_key, record_stats=False) is None
    holder.py_mm_encoder_state = None
    output = scheduler.schedule_request([holder, newcomer], set())
    assert output.scheduled_mm_encoder_items == {2: [0]}


def test_started_request_holds_its_whole_footprint_across_iterations():
    # The token budget splits the head request across iterations, but its
    # first item already allocates storage for all of them, so the bytes it
    # still needs are charged from the start. A request behind it cannot
    # squat that space and leave the head unable to finish.
    scheduler = _scheduler(max_batch_size=8, max_num_tokens=5, cache_capacity=8)
    head = make_mm_request(1, [5, 5])  # second item exceeds this iteration's tokens
    follower = make_mm_request(2, [3])

    output = scheduler.schedule_request([head, follower], set())

    # 8-byte budget: the head charges all 8 (both of its 1-row items) when it
    # starts, leaving nothing for the follower even though only item 0 is
    # encoded this iteration.
    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == []


def test_admission_rejects_requests_larger_than_output_budget():
    # A long-video request whose total embedding footprint can never fit
    # the output budget fails at admission (failing only that request),
    # with guidance to raise encoder_max_num_tokens. Reachable once LLM
    # chunked prefill admits prompts longer than max_num_tokens.
    request = make_llm_request(
        1,
        multimodal_data={
            "video": {"pixel_values_videos": torch.empty(3, 1)},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("video", 0)],
                encoder_token_lengths=[12],
                output_embedding_lengths=[3],
            ),
        },
    )
    with pytest.raises(ValueError, match="raise encoder_max_num_tokens") as exc_info:
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=1 << 30,
            max_output_bytes=2 * 4,  # fits 2 rows; the video needs 3
            bytes_per_encoder_embedding=4,
        )
    assert "Multimodal request 1" in str(exc_info.value)
    assert "effective encoder_max_num_tokens is 1073741824" in str(exc_info.value)


def test_multimodal_scheduler_selects_all_items_and_admits_request_when_batch_fits():
    scheduler = _scheduler(max_batch_size=2, max_num_tokens=10)
    request = make_mm_request(1, [6, 4])

    output = scheduler.schedule_request([request], set())

    # The encoder step is the single encode site: an in-budget batch simply
    # has every pending item selected, and the request still enters the LLM
    # batch in the same iteration (encode runs before the LLM forward).
    assert output.scheduled_mm_encoder_items == {1: [0, 1]}
    assert output.context_requests == [request]


def test_multimodal_scheduler_respects_encoder_batch_size():
    scheduler = _scheduler(max_batch_size=2, max_num_tokens=4)
    request = make_mm_request(1, [1, 1, 1, 1])

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: [0, 1]}
    assert output.context_requests == []


@pytest.mark.parametrize(("costs", "selected"), [([6, 4, 1], [0, 1]), ([12, 1], [0])])
def test_multimodal_scheduler_withholds_request_on_budget_overflow(costs, selected):
    scheduler = _scheduler(max_batch_size=3, max_num_tokens=10)
    request = make_mm_request(1, costs)

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: selected}
    assert output.context_requests == []


def test_multimodal_scheduler_preserves_non_multimodal_requests():
    scheduler = _scheduler(max_batch_size=1, max_num_tokens=1)
    request = make_llm_request(1)
    initialize_multimodal_encoder_request(request, max_num_tokens=1)

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items is None
    assert output.context_requests == [request]


def test_request_rejects_item_above_effective_startup_maximum():
    request = make_mm_request(1, [9])
    request.py_multimodal_data["image"] = {"pixel_values": torch.empty(1)}

    with pytest.raises(ValueError, match="exceeding the effective startup maximum 8"):
        initialize_multimodal_encoder_request(request, max_num_tokens=8)


def test_eager_scheduler_encodes_request_rejected_by_llm_capacity():
    base_scheduler = _BaseScheduler()
    base_scheduler.capacity_scheduler = _RejectMultimodalCapacityScheduler()
    scheduler = _scheduler(
        max_batch_size=1,
        max_num_tokens=8,
        base_scheduler=base_scheduler,
        scheduler_cls=MultimodalEagerEncoderScheduler,
    )
    multimodal_request = make_mm_request(1, [8])
    text_request = make_llm_request(2)
    initialize_multimodal_encoder_request(text_request, max_num_tokens=8)

    output = scheduler.schedule_request([multimodal_request, text_request], set())

    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == [text_request]


@pytest.mark.parametrize("max_batch_size", [1, 3])
def test_eager_whole_requests_finish_without_fragmenting_output_capacity(
    max_batch_size: int,
) -> None:
    scheduler = _scheduler(
        max_batch_size=max_batch_size,
        max_num_tokens=40,
        cache_capacity=40,  # Ten float32 embedding rows.
        scheduler_cls=MultimodalEagerEncoderScheduler,
    )
    requests = [
        make_mm_request(
            request_id,
            [4 * rows for rows in lengths],
            embedding_lengths=lengths,
            prompt_len=sum(lengths),
        )
        for request_id, lengths in enumerate(([4], [4, 6], [2, 6]), start=1)
    ]
    for request in requests:
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=40,
            max_output_bytes=40,
            bytes_per_encoder_embedding=4,
        )

    active = list(requests)
    finished = []
    for _ in range(8):
        output = scheduler.schedule_request(active, set())
        assert output.context_requests or output.scheduled_mm_encoder_items, "Prefill stalled"
        by_id = {request.request_id: request for request in active}
        for request_id, item_indices in (output.scheduled_mm_encoder_items or {}).items():
            state = by_id[request_id].py_mm_encoder_state
            for item_idx in item_indices:
                cache_key = state.item_cache_keys[item_idx]
                scheduler.encoder_cache.commit(
                    cache_key, torch.zeros(state.embedding_lengths[item_idx])
                )
                state.mark_cache_key_ready(cache_key)
        for request in output.context_requests:
            assert is_multimodal_encoder_ready(request)
            request.move_to_next_context_chunk()
            assert request.context_remaining_length == 0
            for cache_key in request.py_mm_encoder_state.pop_all_cache_keys():
                scheduler.encoder_cache.release(cache_key)
            active.remove(request)
            finished.append(request.request_id)
        if not active:
            break

    assert finished == [1, 2, 3]
    assert scheduler.encoder_cache.stats().reserved_bytes == 0
    assert scheduler.encoder_cache.stats().in_use_bytes == 0


@pytest.mark.parametrize(
    ("scheduler_cls", "max_num_tokens", "chunk_size", "reusable_tokens", "expected_items"),
    [
        # The whole request fits one encoder step: keep whole-request batching.
        (MultimodalScheduler, 2, 3, 0, [0, 1]),
        # It does not: encode only the item the proposed chunk uses ...
        (MultimodalScheduler, 1, 3, 0, [0]),
        # ... or end the chunk before the item that cannot be encoded now.
        (MultimodalScheduler, 1, None, 0, [0]),
        # Items inside the confirmed reusable KV prefix are never encoded.
        (MultimodalScheduler, 2, 3, 2, [1]),
        # EAGER follows the chunk, then spends leftover budget on the later item.
        (MultimodalEagerEncoderScheduler, 2, 3, 0, [0, 1]),
    ],
)
def test_scheduler_encodes_only_the_items_of_the_prompt_window(
    scheduler_cls, max_num_tokens, chunk_size, reusable_tokens, expected_items
):
    scheduler = _scheduler(
        max_batch_size=2,
        max_num_tokens=max_num_tokens,
        base_scheduler=_BaseScheduler(chunk_size=chunk_size),
        scheduler_cls=scheduler_cls,
        context_chunk_unit_size=1,
    )
    request = make_mm_request(1, [1, 1], interleaved=True)
    request.estimated_reusable_tokens = reusable_tokens
    request.context_current_position = reusable_tokens

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: expected_items}
    assert output.context_requests == [request]
    assert request.context_chunk_size == 3
    bound_items = [key is not None for key in request.py_mm_encoder_state.item_cache_keys]
    assert bound_items == [item_idx in expected_items for item_idx in range(2)]


def test_eager_encoder_skips_failed_requests() -> None:
    """MultimodalEagerEncoderScheduler must not reserve encoder items for a
    request queued for terminal failure while keeping deferred requests eligible."""
    failed_req = make_mm_request(1, [4])
    deferred_req = make_mm_request(2, [4])

    class _BaseWithFailure:
        def schedule_request(self, active_requests, inflight_request_ids):
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=[],
                generation_requests=[],
                paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=[],
                num_fitting_requests=0,
            )

        def pending_failed_request_ids(self) -> frozenset[int]:
            return frozenset({1})

        def take_lost_kv_requests(self):
            return [(failed_req, "oversized bidirectional block")]

        def release_context_admission(self, req):
            pass

    scheduler = _scheduler(
        max_batch_size=2,
        max_num_tokens=16,
        base_scheduler=_BaseWithFailure(),
        scheduler_cls=MultimodalEagerEncoderScheduler,
        context_chunk_unit_size=32,
    )
    out = scheduler.schedule_request([failed_req, deferred_req], set())
    assert out.scheduled_mm_encoder_items == {2: [0]}
    assert scheduler.pending_failed_request_ids() == frozenset({1})


def test_scheduler_trim_before_unavailable_item_preserves_bidirectional_block() -> None:
    scheduler = _scheduler(
        max_batch_size=1,
        max_num_tokens=1,
        base_scheduler=_BaseScheduler(chunk_size=160),
        context_chunk_unit_size=32,
    )
    request = make_mm_request(1, [1, 1], embedding_lengths=[100, 100], prompt_len=220)
    mask = torch.zeros(220, dtype=torch.int64)
    mask[6:106] = 1
    mask[108:208] = 1
    request.py_multimodal_data["mm_bidirectional_blocks"] = True
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == [request]
    assert request.context_chunk_size == 108


def test_scheduler_trim_ignores_snapshot_point_splitting_bidirectional_block() -> None:
    scheduler = _scheduler(
        max_batch_size=1,
        max_num_tokens=1,
        base_scheduler=_BaseScheduler(chunk_size=192),
        context_chunk_unit_size=32,
    )
    request = make_mm_request(1, [1, 1], embedding_lengths=[130, 50], prompt_len=240)
    mask = torch.zeros(240, dtype=torch.int64)
    mask[40:170] = 1
    mask[172:222] = 1
    request.py_multimodal_data["mm_bidirectional_blocks"] = True
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)
    request.expect_snapshot_points = [160]

    output = scheduler.schedule_request([request], set())

    assert output.context_requests == [request]
    assert request.context_chunk_size == 32


def test_admission_allows_single_bidirectional_item_budget_across_shared_unit() -> None:
    request = make_mm_request(1, [1, 1], embedding_lengths=[100, 100], prompt_len=220)
    mask = torch.zeros(220, dtype=torch.int64)
    mask[6:106] = 1
    mask[108:208] = 1
    request.py_multimodal_data["mm_bidirectional_blocks"] = True
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)

    # Separate bidirectional runs sharing one 32-token unit can be consumed one at a time.
    initialize_multimodal_encoder_request(
        request,
        max_num_tokens=4,
        max_output_bytes=400,
        bytes_per_encoder_embedding=4,
        context_chunk_unit_size=32,
    )

    # Two items inside one contiguous bidirectional run still must fit together.
    contiguous_mask = torch.zeros(220, dtype=torch.int64)
    contiguous_mask[6:206] = 1
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = contiguous_mask.cumsum(0)
    with pytest.raises(ValueError, match="needs 800 bytes of resident encoder output"):
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=4,
            max_output_bytes=400,
            bytes_per_encoder_embedding=4,
            context_chunk_unit_size=32,
        )


def test_multi_item_bidirectional_run_accumulates_across_encoder_steps() -> None:
    scheduler = _scheduler(
        max_batch_size=1,
        max_num_tokens=1,
        base_scheduler=_BaseScheduler(chunk_size=320),
        context_chunk_unit_size=32,
        cache_capacity=300 * _BYTES_PER_ROW,
    )
    request = make_mm_request(1, [1, 1, 1], embedding_lengths=[100, 100, 100], prompt_len=320)
    mask = torch.zeros(320, dtype=torch.int64)
    mask[6:306] = 1
    request.py_multimodal_data["mm_bidirectional_blocks"] = True
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)

    state = request.py_mm_encoder_state
    assert state is not None
    for expected_item in (0, 1):
        output = scheduler.schedule_request([request], set())
        assert output.scheduled_mm_encoder_items == {1: [expected_item]}
        assert output.context_requests == []
        key = state.item_cache_keys[expected_item]
        assert key is not None
        scheduler.encoder_cache.commit(key, torch.zeros(100, 1))
        state.mark_cache_key_ready(key)

    final_output = scheduler.schedule_request([request], set())
    assert final_output.scheduled_mm_encoder_items == {1: [2]}
    assert final_output.context_requests == [request]
    assert request.context_chunk_size == 320

    # A ready run followed by a multi-item run whose later item cannot fit in
    # cache yet trims cleanly to the boundary between runs instead of stalling.
    split_scheduler = _scheduler(
        max_batch_size=2,
        max_num_tokens=2,
        base_scheduler=_BaseScheduler(chunk_size=None),
        context_chunk_unit_size=32,
        cache_capacity=200 * _BYTES_PER_ROW,
    )
    split_runs = [(6, 106), (108, 308)]
    split_req = make_mm_request(2, [1, 1, 1], embedding_lengths=[100, 100, 100], prompt_len=320)
    split_mask = torch.zeros(320, dtype=torch.int64)
    for run_start, run_end in split_runs:
        split_mask[run_start:run_end] = 1
    split_req.py_multimodal_data["mm_bidirectional_blocks"] = True
    split_req.py_multimodal_data["multimodal_embed_mask_cumsum"] = split_mask.cumsum(0)
    initialize_multimodal_encoder_request(
        split_req,
        max_num_tokens=2,
        max_output_bytes=200 * _BYTES_PER_ROW,
        bytes_per_encoder_embedding=_BYTES_PER_ROW,
        context_chunk_unit_size=32,
    )
    chunks = []
    for _ in range(4):
        if split_req.context_remaining_length <= 0:
            break
        step_out = split_scheduler.schedule_request([split_req], set())
        split_state = split_req.py_mm_encoder_state
        assert split_state is not None
        for item_idx in (step_out.scheduled_mm_encoder_items or {}).get(2, []):
            key = split_state.item_cache_keys[item_idx]
            assert key is not None
            split_scheduler.encoder_cache.commit(key, torch.zeros(100, 1))
            split_state.mark_cache_key_ready(key)
        assert step_out.context_requests == [split_req]
        end_pos = split_req.context_current_position + split_req.context_chunk_size
        for run_start, run_end in split_runs:
            assert not (run_start < end_pos < run_end)
        chunks.append(split_req.context_chunk_size)
        split_req.move_to_next_context_chunk()
        release_consumed_mm_items(split_req, split_scheduler.encoder_cache)
    assert split_req.context_remaining_length == 0
    assert chunks == [108, 212]


def test_first_chunk_reclaims_an_output_another_request_is_consuming():
    # Each request holds the item at its chunk start and needs the next item
    # in the same chunk; with the cache full, neither could progress unless
    # the first one may drop the other's held item.
    scheduler = _scheduler(
        max_batch_size=2,
        max_num_tokens=8,
        cache_capacity=8,
        base_scheduler=_BaseScheduler(chunk_size=4),
        context_chunk_unit_size=4,
    )
    first, second = (make_mm_request(rid, [4, 4], interleaved=True) for rid in (1, 2))
    for request in (first, second):
        cache_key = _item_cache_keys(request)[0]
        scheduler.encoder_cache.acquire(cache_key, 4, retain_after_release=False)
        scheduler.encoder_cache.commit(cache_key, torch.ones(1))
        request.py_mm_encoder_state.set_item_cache_key(0, cache_key, ready=True)
    # The second request's next chunk starts at its item 0.
    second.context_current_position = 1

    output = scheduler.schedule_request([first, second], set())

    assert output.scheduled_mm_encoder_items == {1: [1]}
    assert output.context_requests == [first]
    assert second.py_mm_encoder_state.item_cache_keys == [None, None]


@pytest.mark.parametrize(("held_bytes", "shared"), [(4, False), (8, True)])
def test_failed_reclamation_preserves_other_requests_outputs(held_bytes, shared):
    scheduler = _scheduler(
        max_batch_size=1, max_num_tokens=8, cache_capacity=12, context_chunk_unit_size=1
    )
    owner = make_mm_request(1, [1], embedding_lengths=[held_bytes // 4])
    target = make_mm_request(2, [1], embedding_lengths=[2])
    cache = scheduler.encoder_cache
    held_key = _item_cache_keys(owner)[0]
    cache.acquire(held_key, held_bytes, retain_after_release=False)
    cache.commit(held_key, torch.ones(held_bytes // 4))
    owner.py_mm_encoder_state.set_item_cache_key(0, held_key, ready=True)
    if shared:
        cache.acquire(held_key, held_bytes, retain_after_release=False)
    cache.acquire("external-reservation", 12 - held_bytes)
    original_output = cache.get(held_key, record_stats=False)
    before = cache.stats()

    result = scheduler._reclaim_and_acquire_item_cache_entry(
        target.py_mm_encoder_state,
        0,
        _item_cache_keys(target)[0],
        False,
        [owner, target],
        set(),
        scheduler._new_encoder_step(),
    )

    assert result is None
    assert owner.py_mm_encoder_state.item_cache_keys == [held_key]
    assert owner.py_mm_encoder_state.item_ready == [True]
    assert cache.get(held_key, record_stats=False) is original_output
    assert cache.stats() == before
    assert target.py_mm_encoder_state.item_cache_keys == [None]


def test_request_whose_next_chunk_exceeds_one_encoder_step_keeps_its_items():
    # Both items share the first 4-token chunk unit, but one encoder step fits
    # only one item: keep both entries so the outputs accumulate.
    scheduler = _scheduler(
        max_batch_size=2,
        max_num_tokens=1,
        context_chunk_unit_size=4,
    )
    request = make_mm_request(1, [1, 1], interleaved=True)

    output = scheduler.schedule_request([request], set())

    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == []
    assert None not in request.py_mm_encoder_state.item_cache_keys


@pytest.mark.parametrize(
    ("context_chunk_unit_size", "admitted"),
    [
        # Without chunking, every item must be resident at once.
        (None, False),
        # Positions 1 and 3 share a 4-token chunk unit, so both items must be.
        (4, False),
        # In separate 2-token units, only one item is needed at a time.
        (2, True),
    ],
)
def test_admission_checks_only_outputs_resident_at_once(context_chunk_unit_size, admitted):
    request = make_mm_request(1, [1, 1], interleaved=True)
    budget = dict(
        max_num_tokens=1 << 30,
        max_output_bytes=4,  # One 1-row item.
        bytes_per_encoder_embedding=4,
        context_chunk_unit_size=context_chunk_unit_size,
    )

    if admitted:
        initialize_multimodal_encoder_request(request, **budget)
        assert request.py_mm_encoder_state.embedding_lengths == (1, 1)
    else:
        with pytest.raises(ValueError, match="raise encoder_max_num_tokens") as error:
            initialize_multimodal_encoder_request(request, **budget)
        assert ("enable chunked prefill" in str(error.value)) == (context_chunk_unit_size is None)


def test_completed_context_chunk_releases_only_consumed_items():
    request = make_mm_request(1, [1, 1], interleaved=True)
    state = request.py_mm_encoder_state
    cache = TensorLRUCache(16)
    cache_keys = _item_cache_keys(request)
    for item_idx, cache_key in enumerate(cache_keys):
        cache.acquire(cache_key, 4, retain_after_release=False)
        cache.commit(cache_key, torch.ones(1))
        state.set_item_cache_key(item_idx, cache_key, ready=True)
    # Past item 0 (position 1), not yet past item 1 (position 3).
    request.context_current_position = 2

    release_consumed_mm_items(request, cache)

    assert state.item_cache_keys == [None, cache_keys[1]]
    assert cache.stats().item_count == 1


def test_forward_multimodal_encoder_step_scopes_failure_to_item_owners():
    failed = make_mm_request(1, [4])
    unrelated_context = make_llm_request(2)
    unrelated_generation = make_llm_request(3)
    deferred = make_mm_request(4, [4])
    deferred_state = deferred.py_mm_encoder_state
    deferred_state.set_item_cache_key(0, "pending-output", ready=False)
    ready_context = make_mm_request(5, [4], ready=[0])
    handled = []

    def fail_encoder(*_):
        raise MultimodalEncoderRequestError("bad MM output", request_ids={failed.request_id})

    executor = make_partial_executor(
        active_requests=[failed, unrelated_context, unrelated_generation, deferred, ready_context],
        model_engine=SimpleNamespace(forward_multimodal_encoder_items=fail_encoder),
        _handle_errors=lambda error_msg, **kwargs: handled.append((error_msg, kwargs)),
    )

    scheduled_requests = ScheduledRequests()
    scheduled_requests.reset_context_requests([failed, unrelated_context, deferred, ready_context])
    scheduled_requests.append_generation_request(unrelated_generation)
    scheduled_requests.scheduled_mm_encoder_items = {
        failed.request_id: [0],
        deferred.request_id: [0],
    }

    executor._forward_multimodal_encoder_step(scheduled_requests)

    assert scheduled_requests.context_requests == [unrelated_context, ready_context]
    assert scheduled_requests.generation_requests == [unrelated_generation]
    assert scheduled_requests.scheduled_mm_encoder_items is None
    assert handled == [("bad MM output", {"requests": [failed], "charge_budget": False})]
    assert deferred.py_mm_encoder_state is deferred_state
    assert deferred_state.item_cache_keys == ["pending-output"]
    assert not is_multimodal_encoder_ready(deferred)


def test_forward_multimodal_encoder_step_contains_model_contract_error():
    failed = make_mm_request(1, [4])
    failed.py_multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = ("image", 0)
    unrelated = make_llm_request(2)
    handled = []

    def fail_encoder(*_):
        raise MultimodalEncoderRequestError(
            "multimodal_encoder_item_metadata must be a MultimodalItemMetadata"
        )

    engine = SimpleNamespace(forward_multimodal_encoder_items=fail_encoder)

    executor = make_partial_executor(
        active_requests=[failed, unrelated],
        model_engine=engine,
        _handle_errors=lambda error_msg, **kwargs: handled.append((error_msg, kwargs)),
    )

    scheduled_requests = ScheduledRequests()
    scheduled_requests.reset_context_requests([failed, unrelated])
    scheduled_requests.scheduled_mm_encoder_items = {failed.request_id: [0]}

    executor._forward_multimodal_encoder_step(scheduled_requests)

    assert scheduled_requests.context_requests == [unrelated]
    assert scheduled_requests.scheduled_mm_encoder_items is None
    assert len(handled) == 1
    assert "must be a MultimodalItemMetadata" in handled[0][0]
    assert handled[0][1] == {"requests": [failed], "charge_budget": False}


@pytest.mark.parametrize(
    "metadata_path,frame_counts", [("gemma", [33]), ("gemma", [16, 17]), ("shared", [33])]
)
def test_encoder_segment_overflow_only_fails_producers(metadata_path, frame_counts):
    from tensorrt_llm._torch.models.modeling_gemma4_vision import Gemma4VisionModel
    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor
    from tensorrt_llm._torch.models.modeling_multimodal_encoder import prepare_encoder_attn_metadata

    slots = SimpleNamespace(max_num_requests=32, prepare=Mock())
    tower = SimpleNamespace(attn_metadata=slots)

    def encode(pixel_values, image_seq_lens, **kwargs):
        assert pixel_values.shape[:2] == (33, 9)
        if metadata_path == "gemma":
            return Gemma4VisionModel._prepare_attn_metadata(tower, torch.tensor(image_seq_lens))
        return prepare_encoder_attn_metadata(image_seq_lens, slots, max_seq_len=9)

    scheduler = _scheduler(max_batch_size=2, max_num_tokens=20_160)
    model = MultimodalModelMixin()
    model.mm_encoder_groups = [EncoderGroup(("video",), encode)]
    model.multimodal_data_device_paths = []
    model._multimodal_encoder_cache = scheduler.encoder_cache
    vision = SimpleNamespace(patch_size=1, pooling_kernel_size=3, max_soft_tokens=1)
    processor = object.__new__(Gemma4InputProcessor)
    processor._config = SimpleNamespace(vision_config=vision)
    producers = []
    for request_id, count in enumerate(frame_counts, start=1):
        video = processor._dummy_vision_data(vision, count, dtype=torch.float32)
        video["num_frames"] = [count]
        data = {"video": video}
        metadata = processor.get_mm_item_metadata([], data)
        assert metadata.encoder_token_lengths == (9 * count,)
        data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
        request = make_llm_request(request_id, data, prompt_len=count)
        initialize_multimodal_encoder_request(request, max_num_tokens=20_160)
        producers.append(request)
    text = make_llm_request(3)
    requests = [*producers, text]
    selection = scheduler.schedule_request(requests, set())
    batch = ScheduledRequests()
    batch.reset_context_requests(selection.context_requests)
    batch.scheduled_mm_encoder_items = selection.scheduled_mm_encoder_items
    executor = make_partial_executor(
        active_requests=requests,
        model_engine=SimpleNamespace(
            forward_multimodal_encoder_items=bare_mm_item_scheduler(model).forward_items
        ),
        disable_overlap_scheduler=True,
        _handle_errors=Mock(),
    )

    executor._forward_multimodal_encoder_step(batch)

    executor._handle_errors.assert_called_once_with(
        "Encoder attention requires 33 segments, but metadata has 32 slots",
        requests=producers,
        charge_budget=False,
    )
    slots.prepare.assert_not_called()
    assert batch.context_requests == [text]
    executor._update_request_states_tp(batch)
    assert text.context_remaining_length == 0
    text.add_new_token(7, 0)
    text.finish_by(FinishReason.LENGTH, 0)
    assert text.create_response().result.is_final


def test_forward_multimodal_encoder_step_contains_stale_schedule():
    unrelated = make_llm_request(2)
    handled = []

    engine = SimpleNamespace(
        forward_multimodal_encoder_items=bare_mm_item_scheduler(
            MultimodalModelMixin()
        ).forward_items
    )

    executor = make_partial_executor(
        active_requests=[unrelated],
        model_engine=engine,
        _handle_errors=lambda error_msg, **kwargs: handled.append((error_msg, kwargs)),
    )

    scheduled_requests = ScheduledRequests()
    scheduled_requests.reset_context_requests([unrelated])
    scheduled_requests.scheduled_mm_encoder_items = {1: [0]}

    executor._forward_multimodal_encoder_step(scheduled_requests)

    assert scheduled_requests.context_requests == [unrelated]
    assert scheduled_requests.scheduled_mm_encoder_items is None
    assert handled == [
        (
            "Scheduled MM request 1 is no longer active",
            {
                "requests": [],
                "charge_budget": False,
            },
        )
    ]


def test_forward_multimodal_encoder_step_propagates_system_errors():
    failed = make_mm_request(1, [4])

    def fail_encoder(*_):
        raise torch.cuda.OutOfMemoryError("encoder OOM")

    executor = make_partial_executor(
        active_requests=[failed],
        model_engine=SimpleNamespace(forward_multimodal_encoder_items=fail_encoder),
    )

    scheduled_requests = ScheduledRequests()
    scheduled_requests.reset_context_requests([failed])
    scheduled_requests.scheduled_mm_encoder_items = {failed.request_id: [0]}

    with pytest.raises(torch.cuda.OutOfMemoryError, match="encoder OOM"):
        executor._forward_multimodal_encoder_step(scheduled_requests)

    assert scheduled_requests.context_requests == [failed]
    assert scheduled_requests.scheduled_mm_encoder_items == {failed.request_id: [0]}


@pytest.mark.parametrize("work_possible", [False, True])
def test_shared_encoder_step_runs_only_while_a_rank_may_have_mm_work(work_possible):
    engine = Mock(mm_encoder_collective_required=True)
    executor = make_partial_executor(model_engine=engine, _mm_encoder_work_possible=work_possible)

    executor._forward_multimodal_encoder_step(ScheduledRequests())

    # Every rank has the same flag, so all ranks skip the step together.
    assert engine.forward_multimodal_encoder_items.call_count == int(work_possible)


def _executor_for_mm_vote(collective, has_mm_work, peer_has_mm_work, remote_tail=False):
    request = make_mm_request(1, [8]) if has_mm_work else make_llm_request(1)
    width = 1 + int(remote_tail) + int(collective)

    def allgather(values):
        # The peer rank has a batch, and MM work when asked.
        assert len(values) == width
        peer = [1] * width
        if collective:
            peer[-1] = int(peer_has_mm_work)
        return np.array([values, peer])

    return make_partial_executor(
        enable_attention_dp=True,
        _mm_encoder_collective=collective,
        _mm_encoder_work_possible=not peer_has_mm_work,
        _enable_remote_tail_adp=remote_tail,
        model_engine=SimpleNamespace(
            _dspark_confidence_enabled=False,
            cuda_graph_runner=SimpleNamespace(padding_dummy_requests={0: None}),
        ),
        active_requests=[request],
        dist=SimpleNamespace(
            tp_size=2,
            cp_size=1,
            tp_rank=0,
            tp_allgather_int64=Mock(side_effect=allgather),
            tp_cp_allgather_int64=Mock(side_effect=allgather),
        ),
    )


@pytest.mark.parametrize("remote_tail", [False, True], ids=["adp", "remote_tail_adp"])
@pytest.mark.parametrize(
    "has_mm_work,peer_has_mm_work", [(False, False), (True, False), (False, True)]
)
def test_can_queue_vote_carries_mm_work_for_shared_encoder_tp(
    remote_tail, has_mm_work, peer_has_mm_work
):
    executor = _executor_for_mm_vote(True, has_mm_work, peer_has_mm_work, remote_tail)
    batch = SimpleNamespace(batch_size=1, is_attention_dp_phase_idle=False)

    can_queue, _ = executor._can_queue(batch)

    gather = (
        executor.dist.tp_allgather_int64 if remote_tail else executor.dist.tp_cp_allgather_int64
    )
    assert gather.call_args.args[0][-1] == int(has_mm_work)
    assert executor._mm_encoder_work_possible == (has_mm_work or peer_has_mm_work)
    assert can_queue


@pytest.mark.parametrize("remote_tail", [False, True], ids=["adp", "remote_tail_adp"])
def test_can_queue_vote_is_unchanged_without_shared_encoder_tp(remote_tail):
    executor = _executor_for_mm_vote(False, True, True, remote_tail)
    batch = SimpleNamespace(batch_size=1, is_attention_dp_phase_idle=False)

    executor._can_queue(batch)

    # The same vote as before: no MM column, and the step flag is not touched.
    if remote_tail:
        executor.dist.tp_allgather_int64.assert_called_once_with([1, 1])
    else:
        executor.dist.tp_cp_allgather_int64.assert_called_once_with([1])
    assert executor._mm_encoder_work_possible is False


def test_new_request_with_raw_mm_inputs_opens_the_shared_encoder_step():
    executor = make_partial_executor(_mm_encoder_work_possible=False)
    text = SimpleNamespace(request=SimpleNamespace(py_multimodal_data=None))
    embedded = SimpleNamespace(
        request=SimpleNamespace(
            py_multimodal_data={"image": {}, "multimodal_embedding": torch.zeros(1)}
        )
    )
    raw = SimpleNamespace(request=SimpleNamespace(py_multimodal_data={"image": {}}))

    executor._open_mm_encoder_step_for([text, embedded])
    assert executor._mm_encoder_work_possible is False
    executor._open_mm_encoder_step_for([text, raw])
    assert executor._mm_encoder_work_possible is True


def test_shared_encoder_step_flag_keeps_the_ranks_together_over_iterations():
    # Two attention-DP ranks run the executor's per-iteration steps in threads.
    # A request with raw MM inputs arrives at iteration 1 and goes to rank 0,
    # which encodes it at once; its prefill ends at iteration 2. A text-only
    # request arrives at iteration 4. A rank that enters the shared encoder
    # step alone breaks the barrier, as it would hang in a real run.
    vote_barrier = threading.Barrier(2, timeout=10)
    encoder_barrier = threading.Barrier(2, timeout=10)
    slots = [None, None]
    entered = [[], []]
    raw = SimpleNamespace(request=SimpleNamespace(py_multimodal_data={"image": {}}))
    text = SimpleNamespace(request=SimpleNamespace(py_multimodal_data=None))
    new_requests = {1: [raw], 4: [text]}

    def allgather(rank, values):
        slots[rank] = list(values)
        vote_barrier.wait()
        rows = np.array(slots)
        vote_barrier.wait()
        return rows

    def run_rank(rank):
        iteration = [0]

        def forward_items(requests, scheduled_items):
            entered[rank].append(iteration[0])
            encoder_barrier.wait()

        executor = make_partial_executor(
            enable_attention_dp=True,
            _mm_encoder_collective=True,
            _mm_encoder_work_possible=True,
            model_engine=SimpleNamespace(
                mm_encoder_collective_required=True,
                forward_multimodal_encoder_items=forward_items,
                _dspark_confidence_enabled=False,
            ),
            dist=SimpleNamespace(
                tp_size=2,
                cp_size=1,
                tp_rank=rank,
                tp_cp_allgather_int64=lambda values: allgather(rank, values),
            ),
        )
        for iteration[0] in range(6):
            arrivals = new_requests.get(iteration[0], [])
            executor._open_mm_encoder_step_for(arrivals)
            scheduled = ScheduledRequests()
            if rank == 0 and arrivals and arrivals[0] is raw:
                request = make_mm_request(1, [8])
                executor.active_requests.append(request)
                scheduled.scheduled_mm_encoder_items = {request.request_id: [0]}
            executor._forward_multimodal_encoder_step(scheduled)
            executor._can_queue(SimpleNamespace(batch_size=1))
            if iteration[0] == 2:
                # Prefill is done, so the request releases its MM state.
                for request in executor.active_requests:
                    request.py_mm_encoder_state = None

    with ThreadPoolExecutor(2) as pool:
        for result in [pool.submit(run_rank, rank) for rank in range(2)]:
            result.result()

    # Iteration 0 enters on the startup flag. Iteration 3 enters on the vote
    # of iteration 2, before the release reached a vote.
    assert entered[0] == entered[1] == [0, 1, 2, 3]


@pytest.mark.parametrize("collective", [False, True])
def test_idle_rank_with_compiled_model_enters_shared_encoder_step(collective):
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine

    # Whole-model torch.compile hides MultimodalModelMixin behind a wrapper.
    # The gate must not depend on the wrapped model, or an idle rank skips
    # the shared encoder pass while its peers wait for it.
    scheduler = Mock(collective=collective)
    engine = object.__new__(ModelEngine)
    engine.model = torch.compile(torch.nn.Linear(1, 1))
    engine._mm_item_scheduler = scheduler
    engine.mm_encoder_collective_required = scheduler.collective
    executor = make_partial_executor(model_engine=engine)

    executor._forward_multimodal_encoder_step(ScheduledRequests())

    assert not isinstance(engine.model, MultimodalModelMixin)
    assert scheduler.forward_items.call_count == int(collective)
    if collective:
        scheduler.forward_items.assert_called_once_with([], {})


def _executor_for_mm_admission(active_requests, *, max_batch_size=8, max_num_tokens=8):
    return make_partial_executor(
        _mm_encoder_item_scheduling_enabled=True,
        max_num_active_requests=8,
        scheduler=_scheduler(max_batch_size=max_batch_size, max_num_tokens=max_num_tokens),
        model_engine=SimpleNamespace(
            encoder_batch_size=max_batch_size,
            encoder_max_num_tokens=max_num_tokens,
        ),
        active_requests=active_requests,
    )


def _waiting_item(
    request_id: int,
    costs: list[int] | None = None,
    *,
    request_type: RequestType = RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION,
) -> RequestQueueItem:
    multimodal_data = None
    if costs is not None:
        multimodal_data = {
            "image": {"pixel_values": torch.empty(len(costs), 1)},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", item_idx) for item_idx in range(len(costs))],
                encoder_token_lengths=costs,
                output_embedding_lengths=[1] * len(costs),
            ),
        }
    request = Request(
        input_token_ids=[1, 2, 3],
        max_tokens=2,
        type=request_type,
        context_phase_params=(
            ContextPhaseParams([4], request_id, None, None, None, None)
            if request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY
            else None
        ),
    )
    return RequestQueueItem(
        request_id, ExecutorRequest(request, PythonRequestInputs(multimodal_data=multimodal_data))
    )


def test_mm_admission_generation_only_leaves_capacity_in_fcfs_order() -> None:
    gen_only = RequestType.REQUEST_TYPE_GENERATION_ONLY
    waiting = FCFSWaitingQueue(
        [
            _waiting_item(1, [4], request_type=gen_only),
            _waiting_item(2, [4]),
            _waiting_item(3, [1]),
            _waiting_item(4, [1], request_type=gen_only),
        ]
    )
    executor = _executor_for_mm_admission([], max_batch_size=1, max_num_tokens=4)

    admitted, _ = executor._pop_from_waiting_queue(waiting, 0)

    assert [item.id for item in admitted] == [1, 2]
    assert [item.id for item in waiting] == [3, 4]


@pytest.mark.parametrize(
    ("state", "chunk_unit"),
    [
        (LlmRequestState.DISAGG_GENERATION_INIT, None),
        (LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS, None),
        (LlmRequestState.GENERATION_IN_PROGRESS, 4),
        (LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER, None),
        (LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER, 4),
    ],
)
def test_mm_admission_charges_active_request_only_during_local_prefill(
    state: LlmRequestState, chunk_unit: int | None
) -> None:
    parked_context = state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
    request_type = (
        RequestType.REQUEST_TYPE_CONTEXT_ONLY
        if parked_context
        else RequestType.REQUEST_TYPE_GENERATION_ONLY
    )
    item = _waiting_item(1, [4], request_type=request_type)
    assert item.request is not None
    active = executor_request_to_llm_request(item.id, item.request, [], False)
    initialize_multimodal_encoder_request(active, max_num_tokens=4)
    active.state = state
    if state == LlmRequestState.GENERATION_IN_PROGRESS:
        active.context_current_position = active.prompt_len
    executor = _executor_for_mm_admission([active], max_batch_size=1, max_num_tokens=4)
    executor.scheduler.context_chunk_unit_size = chunk_unit
    waiting = FCFSWaitingQueue([_waiting_item(2, [4])])

    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)
    assert [entry.id for entry in admitted] == [2]

    if parked_context:
        active.state = LlmRequestState.CONTEXT_INIT
        waiting = FCFSWaitingQueue([_waiting_item(3, [4])])
        admitted, _ = executor._pop_from_waiting_queue(waiting, 1)
        assert not admitted
        assert [entry.id for entry in waiting] == [3]


def test_mm_admission_does_not_charge_ready_active_request():
    active = make_mm_request(1, [8], ready=(0,))
    waiting = FCFSWaitingQueue([_waiting_item(2, [8])])
    executor = _executor_for_mm_admission([active])

    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)

    assert [item.id for item in admitted] == [2]
    assert not waiting


@pytest.mark.parametrize(
    ("chunk_unit", "eager", "expected_admitted"),
    [(2, False, [2]), (4, False, [2]), (None, False, []), (2, True, [])],
)
def test_mm_admission_charges_only_eligible_active_items(chunk_unit, eager, expected_admitted):
    active = make_mm_request(1, [4, 4], interleaved=True)
    active.context_chunk_size = 2
    waiting = FCFSWaitingQueue([_waiting_item(2, [4])])
    executor = _executor_for_mm_admission([active], max_batch_size=2, max_num_tokens=8)
    executor.scheduler.context_chunk_unit_size = chunk_unit
    executor.scheduler.prepares_future_items = eager

    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)

    assert [item.id for item in admitted] == expected_admitted
    assert [item.id for item in waiting] == ([] if expected_admitted else [2])


def test_mm_admission_charges_next_chunk_after_context_advance() -> None:
    active = make_mm_request(1, [4, 4], ready=(0,), interleaved=True)
    active.context_chunk_size = 2
    active.move_to_next_context_chunk()
    assert active.context_current_position == 2
    assert active.context_chunk_size == 0

    waiting = FCFSWaitingQueue([_waiting_item(2, [4]), _waiting_item(3)])
    executor = _executor_for_mm_admission([active], max_batch_size=1, max_num_tokens=4)
    executor.scheduler.context_chunk_unit_size = 2

    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)

    assert not admitted
    assert [item.id for item in waiting] == [2, 3]

    # A multi-item bidirectional run whose first item is already ready still
    # charges its remaining unready items beyond the first chunk unit.
    bidir_active = make_mm_request(
        10, [4, 4, 4], embedding_lengths=[100, 100, 100], ready=(0,), prompt_len=320
    )
    bidir_mask = torch.zeros(320, dtype=torch.int64)
    bidir_mask[6:306] = 1
    bidir_active.py_multimodal_data["mm_bidirectional_blocks"] = True
    bidir_active.py_multimodal_data["multimodal_embed_mask_cumsum"] = bidir_mask.cumsum(0)
    bidir_active.context_chunk_size = 0

    bidir_waiting = FCFSWaitingQueue([_waiting_item(11, [4])])
    bidir_executor = _executor_for_mm_admission([bidir_active], max_batch_size=1, max_num_tokens=8)
    bidir_executor.scheduler.context_chunk_unit_size = 32

    bidir_admitted, _ = bidir_executor._pop_from_waiting_queue(bidir_waiting, 1)
    assert not bidir_admitted
    assert [item.id for item in bidir_waiting] == [11]


def test_mm_admission_passes_oversized_request_to_validation():
    waiting = FCFSWaitingQueue([_waiting_item(1, [9]), _waiting_item(2, None)])
    executor = _executor_for_mm_admission([], max_num_tokens=8)

    admitted, _ = executor._pop_from_waiting_queue(waiting, 0)

    assert [item.id for item in admitted] == [1, 2]
    assert not waiting


def test_mm_admission_uses_active_request_state_snapshot():
    active = make_mm_request(1, [4])
    active.py_multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = object()
    waiting = FCFSWaitingQueue([_waiting_item(2, [4])])
    executor = _executor_for_mm_admission([active])

    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)

    assert [item.id for item in admitted] == [2]
    assert not waiting


def test_mm_admission_passes_malformed_metadata_to_validation():
    malformed = _waiting_item(1, [4])
    malformed.request.py_multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = object()
    waiting = FCFSWaitingQueue([malformed, _waiting_item(2, [8])])
    executor = _executor_for_mm_admission([])

    admitted, _ = executor._pop_from_waiting_queue(waiting, 0)

    assert [item.id for item in admitted] == [1, 2]
    assert not waiting


def test_mm_admission_respects_encoder_batch_size():
    generation = _waiting_item(3, [1], request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY)
    waiting = FCFSWaitingQueue([generation, _waiting_item(1, [1, 1]), _waiting_item(2, [1])])
    executor = _executor_for_mm_admission([], max_batch_size=1)
    executor._mm_encoder_work_possible = False
    executor._open_mm_encoder_step_for([generation])
    assert not executor._mm_encoder_work_possible

    admitted, _ = executor._pop_from_waiting_queue(waiting, 0)

    assert [item.id for item in admitted] == [3, 1]
    assert [item.id for item in waiting] == [2]


def test_mm_admission_marks_only_admitted_requests():
    """A request the encoder budget defers goes back unadmitted, keeping its queue position."""
    marked = []

    class _RecordingQueue(FCFSWaitingQueue):
        def mark_admitted(self, requests):
            marked.append([item.id for item in requests])

    waiting = _RecordingQueue([_waiting_item(1, [1, 1]), _waiting_item(2, [1])])
    executor = _executor_for_mm_admission([], max_batch_size=1)

    admitted, _ = executor._pop_from_waiting_queue(waiting, 0)

    assert [item.id for item in admitted] == [1]
    assert marked == [[1]]


def test_item_encoder_slices_and_restores_selected_item_order():
    class _Model(MultimodalModelMixin):
        def encode_multimodal_inputs(self, multimodal_params):
            return torch.cat(
                [param.multimodal_data["image"]["pixel_values"] for param in multimodal_params]
            )

    multimodal_param = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.arange(5).unsqueeze(1),
                "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 3]]),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", 0), ("image", 1)],
                encoder_token_lengths=[2, 3],
                output_embedding_lengths=[2, 3],
            ),
        }
    )

    model = _Model()
    encoder_inputs = model.prepare_multimodal_encoder_inputs(
        [(multimodal_param, 1), (multimodal_param, 0)]
    )
    outputs = model.forward_multimodal_encoder_items(encoder_inputs)

    assert [output.squeeze(1).tolist() for output in outputs] == [
        [2, 3, 4],
        [0, 1],
    ]


def test_prepare_multimodal_encoder_inputs_slices_before_device_transfer():
    multimodal_param = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.arange(5).unsqueeze(1),
                "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 3]]),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", 0), ("image", 1)],
                encoder_token_lengths=[2, 3],
                output_embedding_lengths=[2, 3],
            ),
        }
    )

    encoder_inputs = MultimodalModelMixin.prepare_multimodal_encoder_inputs(
        MultimodalModelMixin(), [(multimodal_param, 1)]
    )

    item_param, embedding_lengths, modality = encoder_inputs[0]
    assert modality == "image"
    assert embedding_lengths == (3,)
    assert item_param.multimodal_data["image"]["pixel_values"].squeeze(1).tolist() == [2, 3, 4]
    assert multimodal_param.multimodal_data["image"]["pixel_values"].shape[0] == 5


def test_prepare_multimodal_encoder_inputs_rejects_invalid_metadata_types():
    params = MultimodalParams(multimodal_data={MULTIMODAL_ENCODER_ITEM_METADATA_KEY: ("image", 0)})
    with pytest.raises(MultimodalEncoderContractError, match="must be a MultimodalItemMetadata"):
        MultimodalModelMixin().prepare_multimodal_encoder_inputs([(params, 0)])


def test_strip_mm_encoder_inputs_preserves_embedding_and_runtime_metadata():
    embedding = torch.empty(3, 4)
    mm_data = {
        "image": {"pixel_values": torch.empty(2, 3)},
        "video": {"pixel_values_videos": torch.empty(2, 3)},
        "multimodal_embedding": embedding,
        "multimodal_embed_mask_cumsum": torch.tensor([0, 1]),
    }

    strip_mm_encoder_inputs(mm_data)

    assert "image" not in mm_data
    assert "video" not in mm_data
    assert mm_data["multimodal_embedding"] is embedding
    assert "multimodal_embed_mask_cumsum" in mm_data


def test_terminate_request_releases_multimodal_cache_references_idempotently() -> None:
    request = make_mm_request(1, [4, 4])
    state = request.py_mm_encoder_state
    cache = TensorLRUCache(16)
    cache_key = ("mm_transient", request.request_id, 0)
    cache.acquire(cache_key, 4, retain_after_release=False)
    cache.commit(cache_key, torch.ones(1))
    state.set_item_cache_key(0, cache_key, ready=True)
    # Item 1 is still being encoded, so its entry is only reserved.
    reserved_key = ("mm_transient", request.request_id, 1)
    cache.acquire(reserved_key, 4, retain_after_release=False)
    state.set_item_cache_key(1, reserved_key, ready=False)
    freed = []

    executor = make_partial_executor(
        _mm_encoder_item_scheduling_enabled=True,
        model_engine=SimpleNamespace(mm_encoder_cache=cache),
        resource_manager=SimpleNamespace(free_resources=freed.append),
        _prefetched_request_ids={request.py_request_id},
        _disagg_coordinator=Mock(),
    )

    executor._do_terminate_request(request)

    assert freed == [request]
    assert request.py_mm_encoder_state is None
    assert request.py_multimodal_data == {}
    assert executor._prefetched_request_ids == set()
    executor._disagg_coordinator.forget_request.assert_called_once_with(request)
    stats = cache.stats()
    assert (stats.item_count, stats.in_use_bytes, stats.reserved_bytes) == (0, 0, 0)

    # A repeated termination finds no references left to release.
    executor._do_terminate_request(request)
    assert cache.stats() == stats


def test_mrope_storage_is_retained_for_generation_and_released_at_termination() -> None:
    delta = torch.tensor([[7]], dtype=torch.int32)
    tensor_ref = weakref.ref(delta)
    storage_ref = StorageWeakRef(delta.untyped_storage())
    request = make_llm_request(
        1,
        {"mrope_config": {"mrope_position_deltas": delta}, "image": {"pixels": torch.ones(1)}},
    )
    request.py_mrope_position_delta = delta
    del delta

    resource_manager = Mock(spec=["free_resources"])
    sampler = Mock(spec=["release_request"])
    executor = make_partial_executor(
        resource_manager=resource_manager,
        sampler=sampler,
        previous_batch=SimpleNamespace(requests=[request]),
    )
    result_queue = Mock()
    executor._response_channel.register([request.py_request_id], result_queue)

    executor._release_multimodal_resources(request)
    assert tensor_ref() is request.py_mrope_position_delta
    assert not storage_ref.expired()
    assert set(request.py_multimodal_data) == {"mrope_config"}

    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    executor._free_request_resources(request)
    assert request.py_request_resources_released
    assert not request.py_request_terminated
    assert executor._response_channel.result_wait_queues[request.py_request_id] is result_queue
    assert tensor_ref() is request.py_mrope_position_delta
    assert not storage_ref.expired()
    assert set(request.py_multimodal_data) == {"mrope_config"}

    request.state = LlmRequestState.GENERATION_COMPLETE
    executor._do_terminate_request(request)
    assert request.py_mrope_position_delta is None
    assert request.py_multimodal_data == {}
    assert tensor_ref() is None
    assert storage_ref.expired()
    previous_batch = executor.previous_batch
    assert isinstance(previous_batch, SimpleNamespace)
    assert previous_batch.requests == [request]
    assert not executor._response_channel.result_wait_queues
    assert request.py_request_terminated

    executor._do_terminate_request(request)
    resource_manager.free_resources.assert_called_once_with(request)
    sampler.release_request.assert_called_once_with(request)
    assert storage_ref.expired()


def test_termination_between_chunks_releases_each_remaining_reference_once() -> None:
    """Per-chunk release already returned the consumed item's reference, so a
    request cancelled between two prefill chunks must not release it again."""
    request = make_mm_request(1, [4, 4, 4], interleaved=True)
    state = request.py_mm_encoder_state
    cache = TensorLRUCache(16)
    for item_idx in range(3):
        cache_key = ("mm_transient", request.request_id, item_idx)
        cache.acquire(cache_key, 4, retain_after_release=False)
        # Item 2 is still being encoded, so its entry is only reserved.
        if item_idx < 2:
            cache.commit(cache_key, torch.ones(1))
        state.set_item_cache_key(item_idx, cache_key, ready=item_idx < 2)

    # The first chunk covered item 0, which sits at prompt position 1.
    request.context_current_position = 2
    release_consumed_mm_items(request, cache)
    stats = cache.stats()
    assert (stats.item_count, stats.in_use_bytes, stats.reserved_bytes) == (2, 4, 4)

    executor = make_partial_executor(model_engine=SimpleNamespace(mm_encoder_cache=cache))
    executor._release_multimodal_resources(request)
    stats = cache.stats()
    assert (stats.item_count, stats.in_use_bytes, stats.reserved_bytes) == (0, 0, 0)
    executor._release_multimodal_resources(request)
    assert cache.stats() == stats


def test_weight_invalidation_rejects_live_references():
    invalidations = []
    executor = make_partial_executor(
        model_engine=SimpleNamespace(
            invalidate_multimodal_encoder_cache=lambda: invalidations.append(True)
        )
    )
    executor.invalidate_multimodal_encoder_cache()

    assert invalidations == [True]

    request = make_mm_request(1, [4])
    request.py_mm_encoder_state.set_item_cache_key(0, ("cache", 0), ready=False)
    executor.active_requests = [request]
    with pytest.raises(RuntimeError, match="live multimodal cache references"):
        executor.invalidate_multimodal_encoder_cache()
    assert invalidations == [True]


# ---------------------------------------------------------------------------
# MultimodalEncoderRequestState unit behavior
# ---------------------------------------------------------------------------


def test_mm_encoder_state_enforces_lengths_slot_invariant():
    with pytest.raises(ValueError, match="one cache key per item slot"):
        MultimodalEncoderRequestState(
            item_metadata=MultimodalItemMetadata([("image", 0), ("image", 1)], [4, 7], [2, 3]),
            item_ready=[False, False],
            item_cache_keys=[None],
        )


def test_mm_encoder_state_uses_immutable_admitted_metadata():
    costs = [4, 7]
    request = make_mm_request(1, costs)
    metadata = request.py_multimodal_params.item_metadata
    costs[0] = 100

    assert metadata.encoder_token_lengths == (4, 7)
    assert request.py_mm_encoder_state.item_metadata is metadata
    assert "encoder_token_lengths" not in vars(request.py_mm_encoder_state)
    assert "embedding_lengths" not in vars(request.py_mm_encoder_state)
    with pytest.raises(TypeError):
        metadata.encoder_token_lengths[0] = 100

    scheduler = _scheduler(max_batch_size=2, max_num_tokens=11)
    output = scheduler.schedule_request([request], set())
    assert output.scheduled_mm_encoder_items == {1: [0, 1]}


def test_mm_encoder_state_tracks_prompt_ordered_cache_key_readiness():
    state = MultimodalEncoderRequestState(
        item_metadata=MultimodalItemMetadata([("audio", 0), ("audio", 1)], [4, 7], [2, 3]),
        item_ready=[False, False],
    )
    first_cache_key = ("cache", 0)
    second_cache_key = ("cache", 1)

    state.set_item_cache_key(0, first_cache_key, ready=False)
    state.set_item_cache_key(1, second_cache_key, ready=False)
    state.mark_cache_key_ready(second_cache_key)
    assert state.progress is MultimodalEncoderProgress.PARTIAL
    assert state.pending_item_indices() == [0]

    state.mark_cache_key_ready(first_cache_key)
    assert state.progress is MultimodalEncoderProgress.READY
    assert state.pop_all_cache_keys() == [first_cache_key, second_cache_key]
    assert state.item_cache_keys == [None, None]
    assert state.progress is MultimodalEncoderProgress.PENDING


# MultimodalScheduler over a combined KVCacheV2Scheduler, the default for
# item-scheduled models on KV cache manager V2, with FCFS chunked prefill. The
# KV cache manager is a mock whose contexts draw tokens from one pool;
# everything else is real. Each stall scenario admits all of its requests in
# the first pass, as under attention DP, which skips the executor's MM
# admission gate. With the gate, the newer requests would wait in the queue
# and the same inputs finish on main.
_BYTES_PER_ROW = 4


def _make_v2_multimodal_scheduler(
    *,
    kv_capacity: int,
    max_num_tokens: int,
    encoder_max_num_tokens: int,
    encoder_batch_size: int,
    stable_cache_keys: bool = True,
    context_chunk_unit_size: int | None = None,
    scheduler_cls: type[MultimodalScheduler] = MultimodalScheduler,
) -> tuple[MultimodalScheduler, dict[int, int]]:
    kv_allocated = {}
    manager = Mock(spec=KVCacheManagerV2)
    manager.dkv = None
    manager.kv_connector_manager = None
    manager.completion_admission_blocked.return_value = False
    manager.reserve_context_completion.return_value = True
    manager.is_completion_waiter.return_value = False
    manager.context_replay_tokens.return_value = None
    manager.can_share_inflight_prefix = False
    manager.tokens_per_block = 10
    manager.inforward_snapshot_rows = 0
    manager.enable_block_reuse = False
    manager.enable_joint_kv_cache_reuse = False
    manager._has_cp_helix = False
    manager.max_beam_width = 1
    manager.kv_cache_map = {}

    def prepare_context(request):
        manager.kv_cache_map.setdefault(request.py_request_id, Mock())
        kv_allocated.setdefault(request.py_request_id, 0)
        return True

    def resize_context(request, num_tokens):
        growth = request.context_current_position + num_tokens - kv_allocated[request.py_request_id]
        if growth > kv_capacity - sum(kv_allocated.values()):
            return False
        kv_allocated[request.py_request_id] += max(growth, 0)
        return True

    def free_resources(request):
        manager.kv_cache_map.pop(request.py_request_id, None)
        kv_allocated.pop(request.py_request_id, None)

    manager.prepare_context.side_effect = prepare_context
    manager.resize_context.side_effect = resize_context
    manager.free_resources.side_effect = free_resources
    v2_scheduler = KVCacheV2Scheduler(
        max_batch_size=8,
        max_num_tokens=max_num_tokens,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 10),
    )
    scheduler = scheduler_cls(
        v2_scheduler,
        max_batch_size=encoder_batch_size,
        max_num_tokens=encoder_max_num_tokens,
        # Item-scheduled models emit one embedding row per 4 encoder tokens.
        encoder_cache=TensorLRUCache(encoder_max_num_tokens // 4 * _BYTES_PER_ROW),
        get_item_cache_keys=_item_cache_keys if stable_cache_keys else lambda _request: None,
        bytes_per_encoder_embedding=_BYTES_PER_ROW,
        retain_cache_entries=False,
        context_chunk_unit_size=context_chunk_unit_size,
    )
    return scheduler, kv_allocated


def _inner_v2_scheduler(scheduler: MultimodalScheduler) -> KVCacheV2Scheduler:
    inner = scheduler.scheduler
    assert isinstance(inner, KVCacheV2Scheduler)
    return inner


def _make_v2_request(request_id, prompt_len, item_rows=()):
    if not item_rows:
        return make_llm_request(request_id, prompt_len=prompt_len)
    return make_mm_request(
        request_id,
        [4 * rows for rows in item_rows],
        embedding_lengths=item_rows,
        prompt_len=prompt_len,
    )


def test_eager_scheduler_skips_request_loading_a_kv_prefix() -> None:
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=10,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
        scheduler_cls=MultimodalEagerEncoderScheduler,
        context_chunk_unit_size=10,
    )
    active = make_mm_request(1, [4])
    active.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS

    output = scheduler.schedule_request([active], set())

    assert output.context_requests == []
    assert output.scheduled_mm_encoder_items is None
    assert active.py_mm_encoder_state is not None
    assert active.py_mm_encoder_state.item_cache_keys == [None]

    executor = _executor_for_mm_admission([active], max_batch_size=1, max_num_tokens=4)
    executor.scheduler = scheduler
    waiting = FCFSWaitingQueue([_waiting_item(2, [4])])
    admitted, _ = executor._pop_from_waiting_queue(waiting, 1)
    assert [entry.id for entry in admitted] == [2]


def test_default_wrapper_accepts_retiring_receive_probe_with_v1_scheduler() -> None:
    scheduler = _scheduler(max_batch_size=1, max_num_tokens=10)
    probe = Mock(return_value=True)
    scheduler.set_retiring_gen_receives_probe(probe)
    request = _make_v2_request(1, 10)

    assert scheduler.schedule_request([request], set()).context_requests == [request]
    probe.assert_not_called()


def test_default_wrapper_forwards_live_retiring_receive_probe_to_v2() -> None:
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=0,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
    )
    inner = _inner_v2_scheduler(scheduler)
    inner._DEADLOCK_STALL_ITERS = 2
    cache_manager = inner.kv_cache_manager
    assert isinstance(cache_manager, Mock)
    cache_manager.kv_connector_manager = None
    cache_manager.has_pending_preemption.return_value = False
    probe = Mock(return_value=True)
    scheduler.set_retiring_gen_receives_probe(probe)
    request = _make_v2_request(1, 10)

    for _ in range(inner._DEADLOCK_STALL_ITERS + 1):
        inner._detect_deadlock([request], set(), [request], set(), made_progress=False)
        assert inner._stalled_schedules == 0
    assert probe.call_count >= inner._DEADLOCK_STALL_ITERS + 1

    # Releasing the ownership claim must restore ordinary deadlock detection.
    probe.return_value = False
    inner._detect_deadlock([request], set(), [request], set(), made_progress=False)
    assert inner._stalled_schedules == 1
    inner._detect_deadlock([request], set(), [request], set(), made_progress=False)
    assert inner._failed_requests == [request]


def test_default_wrapper_accepts_async_transfer_manager_with_v1_scheduler() -> None:
    scheduler = _scheduler(max_batch_size=1, max_num_tokens=10)
    transfer_manager = Mock()
    scheduler.set_async_transfer_manager(transfer_manager)
    request = _make_v2_request(1, 10)

    assert scheduler.schedule_request([request], set()).context_requests == [request]
    transfer_manager.has_any_inflight_requests.assert_not_called()


@pytest.mark.parametrize("scheduler_cls", [MultimodalScheduler, MultimodalEagerEncoderScheduler])
def test_wrapper_forwards_async_transfer_manager_to_v2(scheduler_cls) -> None:
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=0,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
        scheduler_cls=scheduler_cls,
    )
    inner = _inner_v2_scheduler(scheduler)
    inner._DEADLOCK_STALL_ITERS = 2
    cache_manager = inner.kv_cache_manager
    assert isinstance(cache_manager, Mock)
    cache_manager.kv_connector_manager = None
    cache_manager.has_pending_preemption.return_value = False
    transfer_manager = Mock()
    transfer_manager.has_any_inflight_requests.return_value = True
    scheduler.set_async_transfer_manager(transfer_manager)
    request = _make_v2_request(1, 10)

    # Finished sends still hold KV pages until they land, so this is not a stall.
    for _ in range(inner._DEADLOCK_STALL_ITERS + 1):
        inner._detect_deadlock([request], set(), [request], set(), made_progress=False)
        assert inner._stalled_schedules == 0

    transfer_manager.has_any_inflight_requests.return_value = False
    inner._detect_deadlock([request], set(), [request], set(), made_progress=False)
    assert inner._stalled_schedules == 1


def test_wrapper_forwards_ctx_demote_threshold() -> None:
    assert _scheduler(max_batch_size=1, max_num_tokens=10).ctx_demote_uncached_tokens == 0

    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=0,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
    )
    _inner_v2_scheduler(scheduler)._ctx_demote_uncached_tokens = 7
    # PyExecutor reads this to decide whether the router publishes uncached-prefill estimates.
    assert scheduler.ctx_demote_uncached_tokens == 7


def test_wrapper_forwards_uncharged_park_ids() -> None:
    assert _scheduler(max_batch_size=1, max_num_tokens=10).uncharged_park_ids == frozenset()

    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=0,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
    )
    _inner_v2_scheduler(scheduler)._uncharged_park_ids = frozenset({3})
    # PyExecutor reads this to keep parks out of batch waiting and to check that each one parked.
    assert scheduler.uncharged_park_ids == frozenset({3})


@pytest.mark.parametrize("scheduler_cls", [MultimodalScheduler, MultimodalEagerEncoderScheduler])
@pytest.mark.parametrize("prompt_len", [11, 15, 19, 20, 21, 25, 29])
def test_prepared_v2_windows_finish_with_one_item_of_output_capacity(scheduler_cls, prompt_len):
    scheduler, allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
        scheduler_cls=scheduler_cls,
    )
    request = _make_v2_request(1, prompt_len, [1, 1])
    mask = torch.zeros(prompt_len, dtype=torch.int64)
    mask[[5, prompt_len - 1]] = 1
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)
    initialize_multimodal_encoder_request(
        request,
        max_num_tokens=4,
        max_output_bytes=4,
        bytes_per_encoder_embedding=4,
        context_chunk_unit_size=10,
    )
    # Estimates never authorize skipping the first image. V2's prepared
    # window starts at zero and must not extend across the prompt tail.
    request.estimated_reusable_tokens = 10
    windows = []
    for _ in range(4):
        output = scheduler.schedule_request([request], set())
        state = request.py_mm_encoder_state
        for item_idx in (output.scheduled_mm_encoder_items or {}).get(1, []):
            cache_key = state.item_cache_keys[item_idx]
            scheduler.encoder_cache.commit(cache_key, torch.zeros(1))
            state.mark_cache_key_ready(cache_key)
        assert output.context_requests == [request]
        assert is_mm_context_chunk_ready(request)
        assert 0 < request.context_chunk_size <= 10
        begin = request.context_current_position
        request.context_current_position += request.context_chunk_size
        windows.append((begin, request.context_current_position))
        release_consumed_mm_items(request, scheduler.encoder_cache)
        if request.context_remaining_length == 0:
            break
    assert windows == [(start, min(start + 10, prompt_len)) for start in range(0, prompt_len, 10)]
    assert scheduler.encoder_cache.stats().in_use_bytes == 0
    scheduler.scheduler.release_context_admission(request)
    assert not allocated


def test_prompt_window_inside_an_item_text_gap_needs_no_encoder_output():
    request = make_mm_request(1, [4], embedding_lengths=[2], prompt_len=6)
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = torch.tensor([0, 0, 1, 1, 2, 2])
    initialize_multimodal_encoder_request(request, max_num_tokens=4)
    assert get_mm_items_for_chunk(request, 2, 3) == [0]
    assert get_mm_items_for_chunk(request, 3, 4) == []
    assert get_mm_items_for_chunk(request, 4, 5) == [0]


def test_v2_prompt_windows_finish_when_whole_request_outputs_exceed_cache_budget():
    scheduler, kv_allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=10,
        encoder_max_num_tokens=8,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
    )
    request = _make_v2_request(1, 30, [1, 1, 1])
    embed_mask = torch.zeros(30, dtype=torch.int64)
    embed_mask[[5, 15, 25]] = 1
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = embed_mask.cumsum(0)
    initialize_multimodal_encoder_request(
        request,
        max_num_tokens=8,
        max_output_bytes=8,
        bytes_per_encoder_embedding=_BYTES_PER_ROW,
        context_chunk_unit_size=10,
    )

    # All outputs require 12 B; only the current window's 4 B need residency.
    for item_idx in range(3):
        output = scheduler.schedule_request([request], set())
        assert output.scheduled_mm_encoder_items == {1: [item_idx]}
        assert output.context_requests == [request]
        assert request.context_chunk_size == 10
        state = request.py_mm_encoder_state
        cache_key = state.item_cache_keys[item_idx]
        scheduler.encoder_cache.commit(cache_key, torch.zeros(1, 1))
        state.mark_cache_key_ready(cache_key)
        assert is_mm_context_chunk_ready(request)
        request.context_current_position += request.context_chunk_size
        release_consumed_mm_items(request, scheduler.encoder_cache)
        assert scheduler.encoder_cache.current_bytes == 0

    assert request.context_remaining_length == 0
    assert state.item_cache_keys == [None, None, None]
    _inner_v2_scheduler(scheduler).kv_cache_manager.free_resources(request)
    assert kv_allocated == {}


def test_eager_item_behind_a_reused_prefix_does_not_block_the_first_chunk() -> None:
    """EAGER binds a waiting request's items from prompt position zero. When KV
    reuse then starts its prefill past such an item, that output must not keep
    the cache space the first chunk's own item needs."""
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=10,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
        scheduler_cls=MultimodalEagerEncoderScheduler,
    )
    manager = _inner_v2_scheduler(scheduler).kv_cache_manager
    text_request = _make_v2_request(1, 10)
    request = _make_v2_request(2, 30, [1, 1])
    mask = torch.zeros(30, dtype=torch.int64)
    mask[[5, 20]] = 1
    request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)
    initialize_multimodal_encoder_request(
        request,
        max_num_tokens=4,
        max_output_bytes=4,
        bytes_per_encoder_embedding=_BYTES_PER_ROW,
        context_chunk_unit_size=10,
    )

    # The text request takes this pass's whole token budget, so the multimodal
    # request gets encoder work only, with its prefill still at position zero.
    output = scheduler.schedule_request([text_request, request], set())
    assert output.context_requests == [text_request]
    assert output.scheduled_mm_encoder_items == {2: [0]}
    state = request.py_mm_encoder_state
    scheduler.encoder_cache.commit(state.item_cache_keys[0], torch.zeros(1, 1))
    state.mark_cache_key_ready(state.item_cache_keys[0])

    # Its first prepare now finds two reusable KV blocks, which cover item 0.
    prepare_context = manager.prepare_context.side_effect

    def prepare_reused_context(req: LlmRequest) -> bool:
        prepared = prepare_context(req)
        if req is request and req.is_first_context_chunk:
            _settle_context_cursor(req, 20, manager.tokens_per_block)
        return prepared

    manager.prepare_context.side_effect = prepare_reused_context

    output = scheduler.schedule_request([request], set())
    assert request.context_current_position == 20
    assert output.context_requests == [request]
    assert output.scheduled_mm_encoder_items == {2: [1]}


def test_reused_prefix_item_of_a_later_chunk_does_not_hold_back_an_earlier_chunk() -> None:
    """Items behind a reused prefix are released for every chunk before any
    chunk selects, so an earlier chunk gets the cache space that a later
    request's skipped item was holding."""
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=40,
        encoder_max_num_tokens=4,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
        scheduler_cls=MultimodalEagerEncoderScheduler,
    )
    manager = _inner_v2_scheduler(scheduler).kv_cache_manager
    text_requests = [_make_v2_request(1, 20), _make_v2_request(2, 20)]
    earlier = _make_v2_request(3, 10, [1])
    later = _make_v2_request(4, 30, [1, 1])
    for request, positions in ((earlier, [5]), (later, [5, 20])):
        mask = torch.zeros(request.prompt_len, dtype=torch.int64)
        mask[positions] = 1
        request.py_multimodal_data["multimodal_embed_mask_cumsum"] = mask.cumsum(0)
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=4,
            max_output_bytes=4,
            bytes_per_encoder_embedding=_BYTES_PER_ROW,
            context_chunk_unit_size=10,
        )

    # The text requests take this pass's whole token budget, so the later
    # request gets encoder work only, with its prefill still at position zero.
    output = scheduler.schedule_request([*text_requests, later], set())
    assert output.context_requests == text_requests
    assert output.scheduled_mm_encoder_items == {4: [0]}
    state = later.py_mm_encoder_state
    scheduler.encoder_cache.commit(state.item_cache_keys[0], torch.zeros(1, 1))
    state.mark_cache_key_ready(state.item_cache_keys[0])

    prepare_context = manager.prepare_context.side_effect
    reused_prefix_of: list[LlmRequest] = []

    def prepare_reused_context(req: LlmRequest) -> bool:
        prepared = prepare_context(req)
        if req is later and req.is_first_context_chunk:
            _settle_context_cursor(req, 20, manager.tokens_per_block)
            reused_prefix_of.append(req)
        return prepared

    manager.prepare_context.side_effect = prepare_reused_context

    output = scheduler.schedule_request([earlier, later], set())
    assert reused_prefix_of == [later]
    assert output.context_requests == [earlier]
    assert output.scheduled_mm_encoder_items == {3: [0]}


@pytest.mark.parametrize("encoder_max_num_tokens", [4, 8])
def test_v2_prompt_window_wait_releases_kv_only_when_output_capacity_blocks(
    encoder_max_num_tokens,
):
    scheduler, kv_allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=30,
        encoder_max_num_tokens=encoder_max_num_tokens,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
    )
    first = _make_v2_request(1, 20, [1, 1])
    waiting = _make_v2_request(2, 10, [1])
    first_mask = torch.zeros(20, dtype=torch.int64)
    first_mask[[0, 10]] = 1
    first.py_multimodal_data["multimodal_embed_mask_cumsum"] = first_mask.cumsum(0)
    waiting_mask = torch.zeros(10, dtype=torch.int64)
    waiting_mask[0] = 1
    waiting.py_multimodal_data["multimodal_embed_mask_cumsum"] = waiting_mask.cumsum(0)
    for request in (first, waiting):
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=encoder_max_num_tokens,
            max_output_bytes=encoder_max_num_tokens,
            bytes_per_encoder_embedding=_BYTES_PER_ROW,
            context_chunk_unit_size=10,
        )

    output = scheduler.schedule_request([first, waiting], set())
    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == [first]
    assert first.context_chunk_size == 10
    # One cache row cannot hold both outputs. Two rows fit, but the first
    # request still takes the only encoder slot; that wait must keep its KV.
    assert (waiting.request_id in kv_allocated) == (encoder_max_num_tokens == 8)
    assert any(waiting.py_mm_encoder_state.item_cache_keys) == (encoder_max_num_tokens == 8)
    for request in (first, waiting):
        for cache_key in request.py_mm_encoder_state.pop_all_cache_keys():
            scheduler.encoder_cache.release(cache_key)
        _inner_v2_scheduler(scheduler).kv_cache_manager.free_resources(request)
    assert kv_allocated == {}


def test_v2_whole_request_pass_does_not_rewind_a_started_window_context():
    scheduler, kv_allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100,
        max_num_tokens=30,
        encoder_max_num_tokens=8,
        encoder_batch_size=1,
        context_chunk_unit_size=10,
    )
    first = _make_v2_request(1, 10, [1])
    started = _make_v2_request(2, 40, [1, 1, 1])
    first.py_multimodal_data["multimodal_embed_mask_cumsum"] = torch.ones(10, dtype=torch.int64)
    started_mask = torch.zeros(40, dtype=torch.int64)
    started_mask[[5, 25, 35]] = 1
    started.py_multimodal_data["multimodal_embed_mask_cumsum"] = started_mask.cumsum(0)
    for request in (first, started):
        initialize_multimodal_encoder_request(
            request,
            max_num_tokens=8,
            max_output_bytes=8,
            bytes_per_encoder_embedding=_BYTES_PER_ROW,
            context_chunk_unit_size=10,
        )
    # A previous window consumed and released item 0. This context has KV
    # progress but holds no encoder outputs while it waits for its later items.
    started.context_current_position = 20
    kv_allocated[started.request_id] = 20
    _inner_v2_scheduler(scheduler).kv_cache_manager.kv_cache_map[started.request_id] = Mock()

    output = scheduler.schedule_request([first, started], set())
    assert output.scheduled_mm_encoder_items == {1: [0]}
    assert output.context_requests == [first]
    assert started.context_current_position == 20
    assert started.request_id in kv_allocated
    assert started.py_mm_encoder_state.item_cache_keys == [None, None, None]
    for request in (first, started):
        for cache_key in request.py_mm_encoder_state.pop_all_cache_keys():
            scheduler.encoder_cache.release(cache_key)
        _inner_v2_scheduler(scheduler).kv_cache_manager.free_resources(request)
    assert kv_allocated == {}


def _run_prefill(scheduler, requests, *, arrivals=None, before_pass=None, max_passes=8):
    """Encode the selected items and run the scheduled chunks each pass, like the executor.

    Requests in ``arrivals`` join at the start of their pass. Returns the pass
    in which each request finished prefill.
    """
    active, finished = list(requests), {}
    for pass_idx in range(1, max_passes + 1):
        active.extend((arrivals or {}).get(pass_idx, ()))
        if before_pass is not None:
            before_pass(pass_idx)
        output = scheduler.schedule_request(active, set())
        requests_by_id = {request.request_id: request for request in active}
        for request_id, item_indices in (output.scheduled_mm_encoder_items or {}).items():
            for item_idx in item_indices:
                state = requests_by_id[request_id].py_mm_encoder_state
                cache_key = state.item_cache_keys[item_idx]
                scheduler.encoder_cache.commit(
                    cache_key, torch.zeros(state.embedding_lengths[item_idx], 1)
                )
                for active_request in active:
                    if active_request.py_mm_encoder_state is not None:
                        active_request.py_mm_encoder_state.mark_cache_key_ready(cache_key)
        for request in output.context_requests:
            assert is_multimodal_encoder_ready(request)
            request.context_current_position += request.context_chunk_size
            if request.context_remaining_length == 0:
                # Prefill consumed the encoder outputs and releases its cache references.
                if request.py_mm_encoder_state is not None:
                    for cache_key in request.py_mm_encoder_state.pop_all_cache_keys():
                        scheduler.encoder_cache.release(cache_key)
                request.py_mm_encoder_state = None
                scheduler.scheduler.kv_cache_manager.free_resources(request)
                active.remove(request)
                finished[request.request_id] = pass_idx
    return finished


@pytest.mark.parametrize("stable_cache_keys", [False, True])
def test_v2_chunked_prefill_spends_encoder_budget_in_admission_order(stable_cache_keys):
    # Two encoder slots; the 12 B output budget holds 3 embedding rows.
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=80,
        max_num_tokens=60,
        encoder_max_num_tokens=12,
        encoder_batch_size=2,
        stable_cache_keys=stable_cache_keys,
    )
    first = _make_v2_request(1, 10, [1])
    second = _make_v2_request(2, 40, [2, 1])
    third = _make_v2_request(3, 80, [1, 1])

    # V2 returns the third request's non-last chunk first, but the encoder
    # budget must still go to the oldest request first. The second request's
    # outputs cannot fit beside the others', and while it waits it must not
    # hold KV cache: the third request needs all 80 tokens to finish.
    assert _run_prefill(scheduler, [first, second, third]) == {1: 1, 3: 3, 2: 4}


def test_v2_partially_encoded_request_is_not_starved_by_older_context():
    # One encoder slot; the 32 B output budget holds 8 embedding rows.
    scheduler, kv_allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100, max_num_tokens=50, encoder_max_num_tokens=32, encoder_batch_size=1
    )
    older = _make_v2_request(1, 80, [1])
    partial = _make_v2_request(2, 20, [4, 4])
    text = _make_v2_request(3, 70)

    def decodes_hold_kv_in_first_pass(pass_idx):
        kv_allocated["decodes"] = 60 if pass_idx == 1 else 0

    # In pass 1 the older request's chunk does not fit beside the decodes, so
    # the second request starts encoding first and fills the output budget.
    # The older request must then not take the token budget the second one
    # needs to finish. It still goes before the text request: V2 never
    # preempts one context for another, so if the text request started first,
    # the two would split the KV cache and deadlock.
    finished = _run_prefill(
        scheduler, [older, partial, text], before_pass=decodes_hold_kv_in_first_pass
    )

    assert finished == {2: 2, 1: 4, 3: 5}


def test_v2_output_budget_wait_does_not_hold_back_newer_requests():
    # One encoder slot; the 32 B output budget holds 8 embedding rows, which
    # the first request fills while it encodes one item per pass.
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=1000, max_num_tokens=60, encoder_max_num_tokens=32, encoder_batch_size=1
    )
    holder = _make_v2_request(1, 30, [2, 2, 2, 2])
    waiting = _make_v2_request(2, 10, [1])
    text = _make_v2_request(3, 10)

    # The second request cannot start encoding until the first one prefills,
    # but a newer request that is ready runs meanwhile.
    finished = _run_prefill(scheduler, [holder, waiting], arrivals={2: [text]})

    assert finished == {1: 4, 2: 5, 3: 2}


def test_v2_context_that_lost_the_encoder_slot_keeps_its_kv_cache():
    # One encoder slot; the 12 B output budget holds 3 embedding rows, enough
    # for both requests, so only the slot keeps the second one waiting.
    scheduler, kv_allocated = _make_v2_multimodal_scheduler(
        kv_capacity=100, max_num_tokens=60, encoder_max_num_tokens=12, encoder_batch_size=1
    )
    first = _make_v2_request(1, 30, [1, 1])
    second = _make_v2_request(2, 10, [1])

    def decodes_take_free_kv_in_passes_2_to_4(pass_idx):
        kv_allocated.pop("decodes", None)
        if 2 <= pass_idx <= 4:
            kv_allocated["decodes"] = 100 - sum(kv_allocated.values())

    # The first request takes the slot for two passes. The second request is
    # served next and must keep its KV cache while it waits for the slot;
    # without it, growing decodes would take that space and delay it.
    finished = _run_prefill(
        scheduler, [first, second], before_pass=decodes_take_free_kv_in_passes_2_to_4
    )

    assert finished == {1: 2, 2: 3}


@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("retain_cache_entries", [False, True])
def test_v2_shared_cache_entry_does_not_block_older_context(
    ready: bool, retain_cache_entries: bool
) -> None:
    scheduler, _ = _make_v2_multimodal_scheduler(
        kv_capacity=20, max_num_tokens=10, encoder_max_num_tokens=12, encoder_batch_size=1
    )
    cache_key = ("shared", 0)
    scheduler.get_item_cache_keys = lambda _request: [cache_key]
    scheduler.retain_cache_entries = retain_cache_entries
    older = _make_v2_request(1, 10, [3])
    holder = _make_v2_request(2, 10, [3])
    cache = scheduler.encoder_cache
    cache.acquire(cache_key, 3 * _BYTES_PER_ROW, retain_after_release=retain_cache_entries)
    holder.py_mm_encoder_state.set_item_cache_key(0, cache_key, ready=False)
    if ready:
        cache.ensure_capacity(3 * _BYTES_PER_ROW)
        cache.commit(cache_key, torch.zeros(3, 1))
        holder.py_mm_encoder_state.mark_cache_key_ready(cache_key)

    # The cache is fully claimed, but sharing its entry needs no extra bytes.
    # The older context keeps FCFS order for both READY hits and reservations.
    assert _run_prefill(scheduler, [older, holder]) == {1: 1, 2: 2}
    stats = cache.stats()
    assert stats.reserved_bytes == stats.in_use_bytes == 0
    assert stats.current_bytes == (3 * _BYTES_PER_ROW if retain_cache_entries else 0)
