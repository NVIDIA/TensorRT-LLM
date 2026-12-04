# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated handoff of the Beam NVFP4 target with its DFlash 2 drafter.

Host-side checks, against expectations written out here rather than derived from the code
under test:

* the auxiliary slot's fixed-width handoff record round-trips, and survives a copy through
  the same per-peer auxiliary transfer layout the NIXL write uses;
* the peer registrar's cache-identity gate accepts equal declarations (or none on both sides)
  and names the differing parts otherwise;
* the Beam model's validation of a received record: identity, transfer id, prompt length and
  full draft-context coverage, each fault refused, and its import into the DFlash worker;
* the worker recipes' transceiver setting refuses a transfer timeout that is not positive;
* the coordinator publishes a receive only once the admission event of the target's KV cache
  manager, which holds the draft layers too, completes;
* the executor ends generation requests no batch reaches yet: an abort of a pending receive
  only once the transceiver reports it safe to free, without a decode; an expired receive is
  failed while in flight; a completed receive survives a stale local deadline; a received request whose context token
  already ends it (budget, end id) is finished with that token instead of being scheduled.
"""

from __future__ import annotations

import hashlib
import json
import types
from unittest.mock import Mock

import pytest
from torch import nn

from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
from tensorrt_llm._torch.disaggregation.native.auxiliary import (
    HANDOFF_RECORD_WORDS,
    AuxBuffer,
    decode_handoff_record,
    encode_handoff_record,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling import (  # noqa: E501
    DISAGG_HANDOFF_VERSION,
    ModelingV2BeamFullModelNvfp4Sm103Tp4,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only

PROMPT = 4097
TRANSFER_ID = 905
IDENTITY = {"version": 1, "parts": {"target_manifest": "1" * 64, "kv_cache_scales": "2" * 64}}


def _digest(identity: dict) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _record(**overrides) -> dict:
    record = {
        "version": DISAGG_HANDOFF_VERSION,
        "identity": _digest(IDENTITY),
        "transfer_id": TRANSFER_ID,
        "prompt_len": PROMPT,
        "draft": {"draft_ctx_len": PROMPT, "next_position": PROMPT},
    }
    record.update(overrides)
    return record


# ---------------------------------------------------------------------------------- record


def test_handoff_record_round_trips_through_its_words():
    record = _record(transfer_id=(1 << 40) + 7)
    words = encode_handoff_record(record)
    assert len(words) == HANDOFF_RECORD_WORDS
    assert words[0] == 1 and words[2] == (1 << 40) + 7 and words[3:6] == [PROMPT, PROMPT, PROMPT]
    assert decode_handoff_record(words) == {**record, "identity": record["identity"][:32]}
    assert decode_handoff_record(encode_handoff_record(_record(draft=None)))["draft"] is None
    assert decode_handoff_record(encode_handoff_record(None)) is None
    with pytest.raises(KeyError, match="draft"):
        encode_handoff_record({key: value for key, value in record.items() if key != "draft"})
    with pytest.raises(ValueError, match="sentinel"):
        encode_handoff_record(_record(draft={"draft_ctx_len": -1, "next_position": -1}))
    with pytest.raises(ValueError, match="128 bits"):
        encode_handoff_record(_record(identity="abc"))
    with pytest.raises(ValueError, match="words"):
        decode_handoff_record([0, 1, 2])


def test_aux_result_carries_the_beam_handoff():
    """Round-trip the Beam request through the AUX result payload."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm.bindings import executor as tllme

    req = LlmRequest(
        request_id=TRANSFER_ID,
        max_new_tokens=8,
        input_tokens=[1] * PROMPT,
        sampling_config=tllme.SamplingConfig(),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    )
    req.add_new_token(17, 0)
    req.py_draft_tokens = [0] * 7
    src = AuxBuffer(max_slot_num=4, beam_width=1, max_draft_len=7, transfer_handoff_aux=True)
    dst = AuxBuffer(max_slot_num=4, beam_width=1, max_draft_len=7, transfer_handoff_aux=True)
    assert len(src.meta.ptrs) == 5 and int(src.meta.item_sizes[4]) == 8 * HANDOFF_RECORD_WORDS
    src_slot, dst_slot = src.alloc_slot().id, dst.alloc_slot().id
    dst_slot = dst.alloc_slot().id  # a different slot index on the receiver
    assert req.py_disagg_handoff is None
    src.fill_slot(src_slot, req)
    assert src.get_slot_handoff(src_slot) is None

    record = _record()
    req.py_disagg_handoff = record
    src.fill_slot(src_slot, req)
    dst.install_payload(dst_slot, src.encode_slot(src_slot))
    assert dst.get_slot_handoff(dst_slot) == {**record, "identity": record["identity"][:32]}
    assert dst.get_slot_tokens(dst_slot) == ([17], [0] * 7)
    req.py_disagg_handoff = None
    src.fill_slot(src_slot, req)
    dst.install_payload(dst_slot, src.encode_slot(src_slot))
    assert dst.get_slot_handoff(dst_slot) is None


# ---------------------------------------------------------------------------------- identity


def _rank_info(identity):
    return RankInfo(
        instance_name="i",
        instance_rank=0,
        tp_size=4,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[57],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        cache_identity=identity,
    )


def test_identity_gate_accepts_equal_or_absent_declarations():
    PeerRegistrar.validate_cache_identity_compatible(_rank_info(None), _rank_info(None))
    PeerRegistrar.validate_cache_identity_compatible(_rank_info(IDENTITY), _rank_info(IDENTITY))
    # The serialized form round-trips the declaration unchanged.
    assert RankInfo.from_bytes(_rank_info(IDENTITY).to_bytes()).cache_identity == IDENTITY


@pytest.mark.parametrize(
    "mine,theirs,match",
    [
        (IDENTITY, None, "one side only"),
        (None, IDENTITY, "one side only"),
        (IDENTITY, {**IDENTITY, "version": 2}, "versions differ"),
        (
            IDENTITY,
            {"version": 1, "parts": {**IDENTITY["parts"], "kv_cache_scales": "3" * 64}},
            r"\['kv_cache_scales'\]",
        ),
        (
            IDENTITY,
            {"version": 1, "parts": {**IDENTITY["parts"], "drafter_manifest": "4" * 64}},
            r"\['drafter_manifest'\]",
        ),
    ],
)
def test_identity_gate_names_what_differs(mine, theirs, match):
    with pytest.raises(ValueError, match=match):
        PeerRegistrar.validate_cache_identity_compatible(_rank_info(mine), _rank_info(theirs))


# ------------------------------------------------------------------------------ Beam handoff


class _StubWorker:
    def __init__(self, export=None):
        self.export = export
        self.imports = []
        self.released = []

    def export_disagg_context(self, request_id):
        return self.export

    def import_disagg_context(self, request_id, draft_ctx_len, next_position):
        self.imports.append((request_id, draft_ctx_len, next_position))

    def release_request_state(self, request_id):
        self.released.append(request_id)


def _bare_model(worker=None):
    model = ModelingV2BeamFullModelNvfp4Sm103Tp4.__new__(ModelingV2BeamFullModelNvfp4Sm103Tp4)
    nn.Module.__init__(model)
    model.spec_worker = worker
    model.use_separate_draft_kv_cache = worker is not None
    model._disagg_identity = IDENTITY
    return model


def test_loaded_workers_compute_the_same_identity_and_detect_changed_scales(tmp_path):
    recipe = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
        "ignore": ["lm_head"],
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"quantization_config": recipe}))
    for name in ("model.safetensors.index.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text("{}")
    (drafter / "model.safetensors.index.json").write_text('{"weight_map": {}}')

    def worker_identity(draft_scale):
        model = _bare_model(_StubWorker())
        model._disagg_identity = None
        model.checkpoint_dir = str(tmp_path)
        model.load_record = {}
        model.kv_cache_record = {
            "dtype": "fp8",
            "target_scales": [1.0],
            "draft_scales": [draft_scale],
        }
        model.model_config = types.SimpleNamespace(mapping=types.SimpleNamespace(world_size=4))
        model.model = types.SimpleNamespace(
            local_kv_heads=2,
            head_dim=128,
            window=512,
            schedule=types.SimpleNamespace(is_sliding=lambda i: i % 2 == 0),
        )
        model.draft_config = types.SimpleNamespace(
            pretrained_config=types.SimpleNamespace(num_hidden_layers=1)
        )
        model.spec_config = types.SimpleNamespace(
            speculative_model=str(drafter),
            max_draft_len=7,
            tokens_per_gen_step=8,
            target_layer_ids=[0],
        )
        return model.disagg_cache_identity()

    sender = worker_identity(2.0)
    assert sender["version"] == DISAGG_HANDOFF_VERSION
    assert set(sender["parts"]) == {
        "target_manifest",
        "tokenizer",
        "layout",
        "kv_cache_scales",
        "handoff",
        "speculation",
        "drafter_manifest",
        "drafter_weights",
    }
    PeerRegistrar.validate_cache_identity_compatible(
        _rank_info(sender), _rank_info(worker_identity(2.0))
    )
    with pytest.raises(ValueError, match=r"\['kv_cache_scales'\]"):
        PeerRegistrar.validate_cache_identity_compatible(
            _rank_info(sender), _rank_info(worker_identity(4.0))
        )

    changed_recipe = {**recipe, "ignore": ["lm_head", "model.layers.*.self_attn.*"]}
    config.write_text(json.dumps({"quantization_config": changed_recipe}))
    with pytest.raises(ValueError, match=r"\['target_manifest'\]"):
        PeerRegistrar.validate_cache_identity_compatible(
            _rank_info(sender), _rank_info(worker_identity(2.0))
        )

    # The matching sidecar overrides the differing inline recipe on the receiving worker.
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(recipe))
    PeerRegistrar.validate_cache_identity_compatible(
        _rank_info(sender), _rank_info(worker_identity(2.0))
    )


def _generation_request(record):
    decoded = None if record is None else decode_handoff_record(encode_handoff_record(record))
    return types.SimpleNamespace(
        py_request_id=11,
        prompt_len=PROMPT,
        context_phase_params=types.SimpleNamespace(req_id=TRANSFER_ID),
        py_disagg_handoff=decoded,
    )


def test_a_matching_record_is_accepted_and_imported():
    worker = _StubWorker()
    model = _bare_model(worker)
    assert model.supports_draft_kv_transfer
    req = _generation_request(_record())
    assert model.validate_disagg_generation_request(req) is None
    model.prepare_disagg_generation_request(req)
    assert worker.imports == [(11, PROMPT, PROMPT)]
    model.release_request_state(11)
    assert worker.released == [11]


def test_target_only_receive_keeps_its_draft_history_private():
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._pending_disagg_imports = {11: (3, 3)}
    worker._untrusted_disagg_contexts = set()
    model = _bare_model(worker)
    req = _generation_request(_record(draft=None))
    assert model.validate_disagg_generation_request(req) is None
    model.prepare_disagg_generation_request(req)
    peer = _generation_request(_record())
    peer.py_request_id = 12
    assert model.validate_disagg_generation_request(peer) is None
    model.prepare_disagg_generation_request(peer)
    assert worker._pending_disagg_imports == {12: (PROMPT, PROMPT)}
    assert worker._untrusted_disagg_contexts == {11}


@pytest.mark.parametrize("first_has_cursor", [False, True], ids=["private", "verified"])
def test_beam_warm_receiver_checks_draft_pages_across_requests(first_has_cursor):
    import numpy as np

    from tensorrt_llm._torch.disaggregation.base import CacheKind
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker
    from tensorrt_llm._torch.speculative.utils import get_disagg_handoff_kwargs

    worker = object.__new__(DFlashWorker)
    worker._pending_disagg_imports, worker._untrusted_disagg_contexts = {}, set()
    model = _bare_model(worker)
    manager = types.SimpleNamespace(holds_draft_layers=True, kv_cache_map={})
    config = types.SimpleNamespace(backend="NIXL", transceiver_runtime="PYTHON")
    hooks = get_disagg_handoff_kwargs(types.SimpleNamespace(model=model), manager, config)
    rx = object.__new__(KvCacheTransceiverV2)
    rx._verify_draft_page_reuse = hooks.get("verify_draft_page_reuse", False)
    rx._context_state_validator = hooks["context_state_validator"]
    rx._transfer_handoff_aux = True
    rx._kv_cache_manager = manager
    rx._draft_reuse_groups = frozenset({1})
    rx._page_table = types.SimpleNamespace(
        layer_groups=[types.SimpleNamespace(kind=CacheKind.PAGED)] * 2
    )
    adapter = Mock(tokens_per_block=32)
    adapter.get_block_ordinals.return_value = np.array([7, 8, 9, 10])
    rx._reuse_adapter = adapter
    session = Mock()
    session.kv_write_verified.return_value = True
    cursor = {"draft_ctx_len": 112, "next_position": 112}

    def receive(rid, draft, cached_tokens, cache):
        record = _record(transfer_id=rid, prompt_len=112, draft=draft)
        request = _generation_request(record)
        request.py_request_id = request.context_phase_params.req_id = rid
        request.prompt_len = 112
        request.is_generation_only_request = True
        manager.kv_cache_map[rid] = cache
        adapter.get_cached_token_count_per_layer_group.return_value = [cached_tokens] * 2
        extent = rx._describe_local(request)
        assert rx._accept_context_state(session, request)
        model.prepare_disagg_generation_request(request)
        return extent.block_ids_per_layer_groups[0].tolist()

    first_cache = Mock()
    first_cache._accept_received_draft_pages.return_value = True
    assert receive(11, cursor if first_has_cursor else None, 0, first_cache) == [7, 8, 9, 10]
    if first_has_cursor:
        first_cache._accept_received_draft_pages.assert_called_once_with(1, 0, 112)
    else:
        first_cache._accept_received_draft_pages.assert_not_called()

    # The next sender has a full cursor. GEN reuses three target pages either way.
    second_cache = Mock()
    second_cache._accept_received_draft_pages.return_value = (
        first_cache._accept_received_draft_pages.called
    )
    assert receive(12, cursor, 96, second_cache) == [-1, -1, -1, 10]
    second_cache._accept_received_draft_pages.assert_called_once_with(1, 3, 112)
    assert worker._pending_disagg_imports.get(12) == ((112, 112) if first_has_cursor else None)
    assert (12 in worker._untrusted_disagg_contexts) == (not first_has_cursor)


def test_the_exported_record_validates_after_the_aux_encoding():
    worker = _StubWorker(export={"draft_ctx_len": PROMPT, "next_position": PROMPT})
    model = _bare_model(worker)
    ctx = types.SimpleNamespace(
        py_disaggregated_params=None,
        request_id=TRANSFER_ID,
        py_request_id=TRANSFER_ID,
        prompt_len=PROMPT,
    )
    exported = model.export_disagg_context_request(ctx)
    assert exported["identity"] == _digest(IDENTITY) and exported["transfer_id"] == TRANSFER_ID
    assert model.validate_disagg_generation_request(_generation_request(exported)) is None


@pytest.mark.parametrize(
    "record,match",
    [
        (None, "no context handoff record"),
        (_record(version=DISAGG_HANDOFF_VERSION + 1), "version"),
        (_record(identity="f" * 64), "identity differs"),
        (_record(transfer_id=TRANSFER_ID + 1), "belongs to transfer"),
        (_record(prompt_len=PROMPT - 1), "4096-token prompt"),
        (_record(draft=None, transfer_id=TRANSFER_ID + 1), "belongs to transfer"),
        (_record(draft={"draft_ctx_len": PROMPT - 1, "next_position": PROMPT}), "covers 4096"),
        (_record(draft={"draft_ctx_len": PROMPT, "next_position": PROMPT + 1}), "next position"),
    ],
)
def test_a_record_that_does_not_fit_is_refused(record, match):
    error = _bare_model(_StubWorker()).validate_disagg_generation_request(
        _generation_request(record)
    )
    assert error is not None and match in error, error


def test_an_ordinary_worker_refuses_a_drafting_peer_and_accepts_its_own():
    model = _bare_model(None)
    assert not model.supports_draft_kv_transfer
    assert "has no drafter" in model.validate_disagg_generation_request(
        _generation_request(_record())
    )
    assert (
        model.validate_disagg_generation_request(_generation_request(_record(draft=None))) is None
    )
    model.prepare_disagg_generation_request(_generation_request(_record(draft=None)))  # no-op


def test_a_worker_transfer_timeout_must_be_positive():
    """The worker recipes' transceiver setting; a transfer that cannot complete is refused."""
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

    config = CacheTransceiverConfig(
        backend="NIXL", transceiver_runtime="PYTHON", kv_transfer_timeout_ms=60000
    )
    assert (config.backend, config.transceiver_runtime, config.kv_transfer_timeout_ms) == (
        "NIXL",
        "PYTHON",
        60000,
    )
    for timeout in (0, -1):
        with pytest.raises(ValidationError, match="greater than 0"):
            CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON", kv_transfer_timeout_ms=timeout
            )


# ------------------------------------------------------------------- receive publication


class _Event:
    def __init__(self, done=False):
        self.done = done

    def query(self):
        return self.done


class _Manager:
    def __init__(self, event):
        self.event = event

    def take_disagg_receive_ready(self, req):
        event, self.event = self.event, None
        return event


def _coordinator(target_event):
    published = []
    deferred_counts = []
    transceiver = types.SimpleNamespace(
        kv_transfer_timeout_ms=None,
        request_and_receive_async=published.append,
        set_gen_deferred_receives=deferred_counts.append,
        deferred_counts=deferred_counts,
    )
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=None,
        kv_cache_manager=_Manager(target_event),
        dist=types.SimpleNamespace(world_size=1),
        effects=None,
        registry=None,
        enable_attention_dp=False,
        draft_kv_cache_manager=None,
        is_kv_manager_v2=True,
        defer_unready_gen_receives=True,
    )
    return coordinator, published


def test_a_receive_waits_for_the_one_admission_event():
    """The target's KV cache manager admits the target and draft layers together, so one
    readiness event gates the receive."""
    target = _Event(done=False)
    coordinator, published = _coordinator(target)
    req = types.SimpleNamespace(py_request_id=4, state=LlmRequestState.DISAGG_GENERATION_INIT)
    fences = coordinator._take_receive_fences([req])
    assert fences[4] is target
    coordinator._unpublished_gen_receives[4] = (req, fences[4])
    coordinator._publish_ready_gen_receives()
    assert published == []
    target.done = True
    coordinator._publish_ready_gen_receives()
    assert published == [req]
    assert coordinator._transceiver.deferred_counts == [1, 0]


# ------------------------------------------------- executor: requests no batch reaches yet

END_ID = 151674


def _gen_request(rid, max_new_tokens, first_token, state, *, num_return_sequences=1):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm.bindings import executor as tllme

    req = LlmRequest(
        request_id=rid,
        max_new_tokens=max_new_tokens,
        input_tokens=list(range(1, 18)),
        sampling_config=tllme.SamplingConfig(1, num_return_sequences=num_return_sequences),
        is_streaming=False,
        end_id=END_ID,
        # As the LLM API sends it: responses carry generated tokens only.
        exclude_input_from_output=True,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=tllme.ContextPhaseParams(
            [first_token], 9000 + rid, None, [], 0, "tcp://127.0.0.1:1"
        ),
    )
    req.state = state
    return req


class _Transceiver:
    """A Python transceiver whose receive cancellation is safe once ``drained`` holds."""

    kv_transfer_timeout_ms = 60000
    cancel_gen_logically = KvCacheTransceiver.cancel_gen_logically
    closed_gen_admission_ids = KvCacheTransceiver.closed_gen_admission_ids
    supports_group_receive_cancellation = KvCacheTransceiver.supports_group_receive_cancellation
    supports_idle_request_cancellation = KvCacheTransceiver.supports_idle_request_cancellation
    supports_no_context_gen_cancellation = KvCacheTransceiver.supports_no_context_gen_cancellation

    def __init__(self, drained):
        self.drained = set(drained)
        self.cancel_calls = []

    def cancel_request(self, req):
        self.cancel_calls.append(req.py_request_id)
        return req.py_request_id in self.drained

    def has_inflight_transfer(self, req):
        return req.py_request_id not in self.drained

    def commit_blocks_for_reuse(self, req):
        pass


def _executor(requests, transceiver, canceled=()):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    failures = []
    effects = types.SimpleNamespace(
        fail_requests=lambda msg, reqs, charge_budget: failures.append(
            (msg, [r.py_request_id for r in reqs])
        )
    )
    executor = PyExecutor.__new__(PyExecutor)
    executor.kv_cache_transceiver = transceiver
    executor.enable_attention_dp = False
    executor.active_requests = list(requests)
    executor.canceled_req_ids = list(canceled)
    executor.max_seq_len = 8192
    executor.iter_counter = 0
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    # PyExecutor.disagg builds this coordinator on first use; the shell supplies it.
    executor._disagg_coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=None,
        kv_cache_manager=None,
        dist=None,
        effects=effects,
        registry=None,
        enable_attention_dp=False,
    )
    executor.disagg._started_gen_receives.update((req.py_request_id, req) for req in requests)
    return executor, failures


def test_a_pending_receive_is_aborted_without_a_decode_once_safe_to_free():
    from tensorrt_llm.bindings import executor as tllme

    req = _gen_request(1, 16, 77, LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
    transceiver = _Transceiver(drained=())
    executor, failures = _executor([req], transceiver, canceled=[1])
    # The sender may still be writing: nothing ends, and the abort stays pending for a retry.
    executor._cancel_pending_gen_receives()
    assert executor.active_requests == [req] and executor.canceled_req_ids == [1]
    assert executor._pending_transfer_responses == []
    transceiver.drained.add(1)
    executor._cancel_pending_gen_receives()
    assert transceiver.cancel_calls == [1, 1]
    assert executor.active_requests == [] and executor.canceled_req_ids == []
    assert executor._pending_response_terminations == [req]
    ((rid, response),) = executor._pending_transfer_responses
    response.result.deserialize()
    assert rid == 1 and response.result.is_final
    assert response.result.output_token_ids == [[]], "the aborted request decoded"
    assert response.result.finish_reasons == [tllme.FinishReason.CANCELLED]
    assert failures == []


def test_cancelled_child_receive_delivers_once_to_parent_with_context_usage():
    from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
    from tensorrt_llm.bindings import executor as tllme
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    parent = _gen_request(1, 16, 77, LlmRequestState.DISAGG_GENERATION_INIT, num_return_sequences=2)
    parent.create_child_request(9)
    (child,) = parent.child_requests
    child.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    usage = {"prompt_tokens": 17, "prompt_tokens_details": {"cached_tokens": 5}}
    child.py_disaggregated_params = DisaggregatedParams(ctx_usage=usage)
    child.py_ctx_computed_tokens = 12
    transceiver = _Transceiver(drained=())
    executor, failures = _executor([child], transceiver, canceled=[1])
    channel = ResponseChannel()
    executor._enqueue_responses = channel.publish
    terminated = []
    executor._terminate_request = terminated.append

    executor._cancel_pending_gen_receives()
    executor._flush_pending_transfer_responses()
    assert not channel.responses and not terminated
    transceiver.drained.add(9)
    for _ in range(2):
        executor._cancel_pending_gen_receives()
        executor._flush_pending_transfer_responses()

    assert list(channel.responses) == [1] and terminated == [child] and not failures
    (response,) = channel.responses[1]
    response.result.deserialize()
    assert response.request_id == 1
    assert response.result.finish_reasons == [tllme.FinishReason.CANCELLED]
    assert response.result.ctx_computed_tokens == 12
    assert response.result.ctx_usage == usage
    assert response.result.ctx_usage["prompt_tokens_details"] is not usage["prompt_tokens_details"]


def test_only_an_inflight_receive_can_fail_its_transfer_deadline():
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState as State

    in_flight = _gen_request(2, 16, 77, State.DISAGG_GENERATION_TRANS_IN_PROGRESS)
    late = _gen_request(3, 16, 78, State.DISAGG_GENERATION_TRANS_COMPLETE)
    on_time = _gen_request(4, 16, 79, State.DISAGG_GENERATION_TRANS_COMPLETE)
    for req in (in_flight, late):
        req.py_kv_transfer_timed_out = True
    transceiver = _Transceiver(drained=(3, 4))
    executor, failures = _executor([in_flight, late, on_time], transceiver)
    executor._cancel_pending_gen_receives()
    # Both completed receives remain eligible for handoff, even after local clock skew.
    assert failures == []
    assert executor.active_requests == [in_flight, late, on_time]
    assert in_flight.state == State.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert late.state == State.DISAGG_GENERATION_TRANS_COMPLETE
    assert on_time.state == State.DISAGG_GENERATION_TRANS_COMPLETE
    transceiver.drained.add(2)
    executor._cancel_pending_gen_receives()
    assert failures[-1] == ("Request 2 timed out", [2])
    assert in_flight.state == State.DISAGG_TRANS_ERROR
    assert transceiver.cancel_calls == [2, 2]


@pytest.mark.parametrize(
    "max_new_tokens,first_token,reason,finished",
    [
        (1, 77, "LENGTH", True),
        (2, 77, None, False),
        (8, END_ID, "END_ID", True),
    ],
)
def test_a_receive_whose_first_token_ends_the_request_is_not_scheduled(
    max_new_tokens, first_token, reason, finished
):
    from tensorrt_llm.bindings import executor as tllme

    req = _gen_request(
        5, max_new_tokens, first_token, LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    )
    transceiver = _Transceiver(drained=(5,))
    # Group cancellation inspects the same ready candidates before the first-token check.
    transceiver.supports_group_receive_cancellation = Mock(return_value=True)
    executor, _ = _executor([req], transceiver)
    executor.dist = types.SimpleNamespace(mapping=types.SimpleNamespace(has_cp_helix=lambda: False))
    executor.enable_iter_perf_stats = False
    executor._is_kv_manager_v2 = False
    executor._benchmark_fill_phase_active = False
    executor.perf_manager = Mock()
    executor.sampler = types.SimpleNamespace(max_seq_len=executor.max_seq_len)
    executor.should_exclude_last_generation_logits = False
    executor.resource_manager = types.SimpleNamespace(resource_managers={})
    executor._first_token_timer = None
    executor._finish_gen_requests_ended_by_first_token()
    if not finished:
        assert executor.active_requests == [req]
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        assert executor._pending_transfer_responses == []
        return
    assert executor.active_requests == [] and executor._pending_response_terminations == [req]
    ((rid, response),) = executor._pending_transfer_responses
    response.result.deserialize()
    assert rid == 5 and response.result.is_final
    assert response.result.output_token_ids == [[first_token]]
    assert response.result.finish_reasons == [getattr(tllme.FinishReason, reason)]
