# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for multimodal state on the strict engine.v1 wire."""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import time
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from PIL import Image

from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import ErrorResponse
from tensorrt_llm.executor.zmq_wire import (
    ChannelTag,
    StrictProtoWireError,
    decode_step_frame,
    encode_generation_requests,
    encode_step_responses,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.codec import (
    ZmqStepResponse,
    ZmqStepResult,
    decode_request_proto,
    multimodal_requires_v1_3,
)
from tensorrt_llm.executor.zmq_wire.tensor_handles import (
    decode_external_tensor_handle,
    encode_external_tensor_handle,
    release_external_tensor_handle,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import (
    get_global_wire_stats,
    reset_global_wire_stats,
    worker_decode_raw_frame,
    worker_publish_responses,
)
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalInputLayout,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame, proxy_send_request
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _Queue:
    def __init__(self) -> None:
        self.hmac_key = os.urandom(32)
        self.sent: list[bytes] = []

    def send_raw(self, data: bytes) -> None:
        self.sent.append(data)


@pytest.fixture(autouse=True)
def _strict_wire_counters(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "strict")
    reset_global_wire_stats()
    yield
    assert get_global_wire_stats()["pickle_fallbacks"] == 0
    reset_global_wire_stats()


def _request(
    mm: MultimodalParams | None = None,
    dp: DisaggregatedParams | None = None,
    *,
    request_id: int = 89,
) -> GenerationRequest:
    return GenerationRequest(
        [10, 20, 30, 40, 50, 60],
        sampling_params=SamplingParams(end_id=2, max_tokens=5),
        multimodal_params=mm,
        disaggregated_params=dp,
    ).set_id(request_id)


def _round_trip(req: GenerationRequest):
    queue = _Queue()
    assert proxy_send_request(queue, req, mode="strict")
    (raw,) = queue.sent
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)
    channel, _, payload = unpack_raw_frame(raw, queue.hmac_key)
    assert channel == ChannelTag.CLIENT_MESSAGE
    (wire,) = pb.session_pb2.ClientMessage.FromString(payload).submit_batch.requests
    return rebuilt, wire


def _assert_payload(actual, expected) -> None:
    assert (
        isinstance(actual, dict) if isinstance(expected, dict) else type(actual) is type(expected)
    )
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_payload(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_payload(a, e)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("form", "features", "location"),
    [("single", 4, "inline_bytes"), ("list", 2**16, "shm"), ("modalities", 4, "inline_bytes")],
)
def test_embeddings_round_trip(form: str, features: int, location: str) -> None:
    image = torch.arange(2 * features, dtype=torch.float32).reshape(2, features)
    audio = image[:1].clone()
    embeddings = {
        "single": image,
        "list": [image, audio],
        "modalities": {
            "audio": audio,
            "image": [{"mm_embeddings": image, "item_size": torch.tensor([2]), "fps": None}],
        },
    }[form]
    refs = [("image", 0)] if form == "single" else [("image", 0), ("audio", 0)]
    lengths = [2] if form == "single" else [2, 1]
    hashes = [[-1] * 8, [2] * 8][: len(refs)]
    positions = [1, 4][: len(refs)]
    metadata = MultimodalItemMetadata(
        refs,
        lengths,
        lengths,
        {
            "image": {"grid": MultimodalItemPartition.packed((2,), axis=-1)},
            **({"audio": {}} if form != "single" else {}),
        },
    )
    mm = MultimodalParams(
        multimodal_input=MultimodalInput.from_components(
            hashes, positions, lengths, mm_uuids=[None] * len(refs)
        ),
        multimodal_data={
            "multimodal_embedding": embeddings,
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        },
        multimodal_runtime=MultimodalRuntimeData(1, 4, torch.tensor([0, 1, 2, 2, 3, 3])),
        input_ids_start_offset=7,
    )
    rebuilt, wire = _round_trip(_request(mm))
    assert wire.mm.mode == pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS
    assert len(wire.mm.embedding_items) == len(refs)
    expected_locations = {location, "inline_bytes"}
    assert {
        item.tensor.WhichOneof("location") for item in wire.mm.embedding_items
    } == expected_locations
    assert [
        (item.modality, item.prompt_offset, item.token_length) for item in wire.mm.embedding_items
    ] == (
        [("audio", 4, 1), ("image", 1, 2)]
        if form == "modalities"
        else [(mod, pos, length) for (mod, _), pos, length in zip(refs, positions, lengths)]
    )
    actual = rebuilt.multimodal_params
    assert actual.multimodal_input == mm.multimodal_input
    assert actual.item_metadata == metadata
    assert actual.input_ids_start_offset == 7
    runtime = actual.multimodal_runtime
    assert (runtime.past_seen_token_num, runtime.chunk_end_pos) == (1, 4)
    assert (runtime.num_cached_mm_tokens, runtime.num_mm_tokens_in_chunk) == (0, 2)
    torch.testing.assert_close(runtime.embed_mask_cumsum, mm.multimodal_runtime.embed_mask_cumsum)
    _assert_payload(actual.embeddings, embeddings)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _with_host(handle: dict, host_id: str | None = None) -> dict:
    if "method_key" not in handle:
        return dict(handle)
    return {**handle, "host_id": socket.gethostname() if host_id is None else host_id}


def _cuda_handle() -> dict:
    return SharedTensorContainer(
        method_key=1,
        tensor_handle=(
            torch.Tensor,
            (2, 3),
            (1, 3),
            2,
            torch.storage.TypedStorage,
            torch.float16,
            1,
            # PyTorch's cudaMalloc descriptor has a version and type prefix.
            b"\x03c" + bytes(range(64)),
            64,
            512,
            False,
            b"/torch_ref_123",
            4,
            b"E" * 64,
            True,
        ),
    ).dump_to_dict()


def _nixl_handle() -> dict:
    return dict(
        transport="nixl",
        dtype="torch.int64",
        shape=[2, 3],
        strides=[3, 1],
        byte_size=48,
        expires_at_unix_ms=2**48,
        agent_name="encoder-1",
        endpoint="encoder.example:1234",
        xfer_descriptor=b"\x00\xffnixl",
        lease_id="lease-2",
    )


def _blob_handle() -> dict:
    return dict(
        transport="shm_or_blob",
        dtype="torch.float16",
        shape=[2, 3],
        strides=[3, 1],
        byte_size=12,
        expires_at_unix_ms=2**48,
        blob_id=42,
        digest=b"\xab" * 32,
    )


@pytest.mark.parametrize("kind", ["cuda", "nixl"])
def test_disagg_request_round_trip(kind: str) -> None:
    def _distinct_handle(tag: int) -> dict:
        if kind == "cuda":
            h = _cuda_handle()
            h["storage_handle"] = base64.b64encode(bytes([tag]) + bytes(range(1, 66))).decode(
                "ascii"
            )
            return h
        h = _nixl_handle()
        h["lease_id"] = f"lease-{tag}"
        return h

    embed_handle = _distinct_handle(10)
    ids_handle = _distinct_handle(11)
    deltas_handle = _distinct_handle(12)
    layout = MultimodalInputLayout(
        prompt_token_ids=[10, 20, 30, 40, 50, 60],
        multimodal_lengths=[3],
        multimodal_positions=[1],
        multimodal_embedding_lengths=[2],
        multimodal_item_run_cu_offsets=[0, 2],
        multimodal_run_positions=[1, 4],
        multimodal_run_lengths=[2, 1],
        special_token_offsets=[],
        item_types=[-1],
    )
    embed_handle["metadata"] = {"image_grid_thw": [[1, 2, 2]], "token": 2**53 + 1}
    dp = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[embed_handle],
        multimodal_hashes=[[-(2**31), 2**31 - 1, 0, -1, 1, 2, 3, 4]],
        mrope_position_ids_handle=ids_handle,
        mrope_position_deltas_handle=deltas_handle,
        multimodal_input_layout=layout,
        multimodal_positions=[1],
        multimodal_lengths=[3],
    )
    msg = encode_generation_requests([_request(dp=dp)], strict=True)
    (wire,) = msg.submit_batch.requests
    assert wire.mm.disagg_embedding_handles[0].WhichOneof("transport") == (
        "cuda_ipc" if kind == "cuda" else "nixl"
    )
    decoded = decode_request_proto(wire)
    expected_embed = _with_host(embed_handle)
    expected_ids = _with_host(ids_handle)
    expected_deltas = _with_host(deltas_handle)
    assert decoded.disagg["multimodal_embedding_handles"] == [expected_embed]
    assert decoded.disagg["mrope_position_ids_handle"] == expected_ids
    assert decoded.disagg["mrope_position_deltas_handle"] == expected_deltas
    if kind == "cuda":
        descriptor = wire.mm.disagg_embedding_handles[0].cuda_ipc
        assert descriptor.storage_handle == bytes([10]) + bytes(range(1, 66))
        mm = MultimodalParams(
            multimodal_data={
                "multimodal_embedding": [embed_handle],
                "mrope_config": {
                    "mrope_position_ids": ids_handle,
                    "mrope_position_deltas": deltas_handle,
                },
            }
        )
        rebuilt, admitted_wire = _round_trip(_request(mm=mm, dp=dp))
        assert admitted_wire.mm.disagg_embedding_handles[0].WhichOneof("transport") == "cuda_ipc"
        assert rebuilt.multimodal_params.embeddings == [expected_embed]
        expected_dp = DisaggregatedParams(
            request_type=dp.request_type,
            multimodal_embedding_handles=[expected_embed],
            multimodal_hashes=dp.multimodal_hashes,
            mrope_position_ids_handle=expected_ids,
            mrope_position_deltas_handle=expected_deltas,
            multimodal_input_layout=dp.multimodal_input_layout,
            multimodal_positions=dp.multimodal_positions,
            multimodal_lengths=dp.multimodal_lengths,
        )
        assert rebuilt.disaggregated_params == expected_dp
        assert (
            rebuilt.multimodal_params.embeddings[0]
            is rebuilt.disaggregated_params.multimodal_embedding_handles[0]
        )
        mrope_cfg = rebuilt.multimodal_params.multimodal_data["mrope_config"]
        assert (
            mrope_cfg["mrope_position_ids"]
            is rebuilt.disaggregated_params.mrope_position_ids_handle
        )
        assert (
            mrope_cfg["mrope_position_deltas"]
            is rebuilt.disaggregated_params.mrope_position_deltas_handle
        )


def _publishing_worker(queue: _Queue, clients: set[int]) -> SimpleNamespace:
    return SimpleNamespace(
        result_queue=queue,
        frontend_result_queues=None,
        _refused_client_ids=set(),
        _results={},
        _has_background_error=lambda: False,
        _pop_result=lambda _: None,
        _wire_external_tensor_result_clients=clients,
    )


def test_encoder_only_result_publishes_all_external_tensors() -> None:
    handles = [_cuda_handle(), _nixl_handle()]
    handles[0]["metadata"] = {"video_grid_thw": [[1, 2, 2]], "options": (True, None, b"")}
    ids = _cuda_handle()
    deltas = _nixl_handle()
    queue = _Queue()
    rebuilt, wire = _round_trip(_request())
    assert wire.accepts_external_tensor_results
    assert rebuilt._accepts_external_tensor_results
    worker = _publishing_worker(queue, {rebuilt.id})
    result = ZmqStepResult(
        output_token_ids=[[]],
        is_final=True,
        is_request_done=True,
        mm_embedding_handles=handles,
        mrope_position_ids_handle=ids,
        mrope_position_deltas_handle=deltas,
    )
    assert worker_publish_responses(worker, [ZmqStepResponse(89, 89, result=result)], mode="strict")
    (raw,) = queue.sent
    (response,) = proxy_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(response, ZmqStepResponse)
    assert response.result.is_final and response.result.is_request_done
    assert response.result.mm_embedding_handles == [_with_host(h) for h in handles]
    assert response.result.mrope_position_ids_handle == _with_host(ids)
    assert response.result.mrope_position_deltas_handle == _with_host(deltas)


@pytest.mark.parametrize("prebuilt", [False, True])
def test_cpu_handle_is_forwarded_without_consuming_the_export_twice(prebuilt: bool) -> None:
    tensor = torch.arange(20, dtype=torch.float32).reshape(4, 5)[1:, ::2]
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    assert "metadata" not in handle
    handle["metadata"] = {"image_grid_thw": [[1, 2, 2]]}
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    original = None
    if prebuilt:
        original = (
            encode_generation_requests([_request(mm)], strict=True).submit_batch.requests[0].mm
        )
        original.embedding_items[0].handle.ClearField("request_export_index")
        mm = cast(MultimodalParams, original)
    dp = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[json.loads(json.dumps(handle))],
        multimodal_hashes=[[1] * 8],
    )
    rebuilt, wire = _round_trip(_request(mm, dp))
    descriptor = wire.mm.embedding_items[0].handle
    assert descriptor.shm_or_blob.HasField("torch_shm")
    assert descriptor.HasField("request_export_index")
    assert (
        descriptor.request_export_index == wire.mm.disagg_embedding_handles[0].request_export_index
    )
    if original is not None:
        assert not original.embedding_items[0].handle.HasField("request_export_index")
    expected_handle = _with_host(handle)
    assert rebuilt.disaggregated_params.multimodal_embedding_handles == [expected_handle]
    assert rebuilt.multimodal_params.embeddings == [expected_handle]
    assert (
        rebuilt.multimodal_params.embeddings[0]
        is (rebuilt.disaggregated_params.multimodal_embedding_handles[0])
    )
    assert rebuilt.multimodal_params.to_tensor("multimodal_data") is None
    (restored,) = rebuilt.multimodal_params.embeddings
    torch.testing.assert_close(restored, tensor)
    assert restored.stride() == tensor.stride()
    assert restored.storage_offset() == tensor.storage_offset()


def test_cpu_layout_and_lease_survive_legacy_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    class Decline:
        def send(self, frame, **kwargs):
            return False

    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    handle.update(
        metadata={"retained_token_counts": [2, 0]},
        expires_at_unix_ms=2**48,
        host_id=socket.gethostname(),
    )
    old_id = handle["trtllm_export_id"]
    alias = json.loads(json.dumps(handle))
    mm = MultimodalParams(multimodal_data={"image": {"a": handle, "b": alias}})
    released = _record_releases(monkeypatch)
    assert not proxy_send_request(
        _Queue(), _request(mm), mode="auto", request_sender=Decline(), peer_protocol_minor=2
    )
    assert not released
    assert alias == handle
    assert handle["trtllm_export_id"] != old_id
    assert handle["metadata"] == {"retained_token_counts": [2, 0]}
    assert handle["host_id"] == socket.gethostname()
    assert handle["expires_at_unix_ms"] == 2**48
    mm.release_handles()
    assert released == [handle]


def test_strict_rejection_releases_typed_and_native_cuda_alias_once(monkeypatch):
    released = []
    monkeypatch.setattr(SharedTensorContainer, "release_dict", staticmethod(released.append))
    handle = _cuda_handle()
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS)
    typed = mm.embedding_items.add().handle
    typed.CopyFrom(encode_external_tensor_handle(handle))
    typed.request_export_index = 1
    other = dict(handle, ref_counter_offset=handle["ref_counter_offset"] + 1)
    dp = DisaggregatedParams(multimodal_embedding_handles=[dict(handle), other])
    with pytest.raises(StrictProtoWireError, match="protocol v1.3"):
        proxy_send_request(
            _Queue(), _request(cast(MultimodalParams, mm), dp), mode="strict", peer_protocol_minor=2
        )
    assert sorted(h["ref_counter_offset"] for h in released) == [4, 5]


@pytest.mark.parametrize("path", ["decode", "strict", "pickle", "result"])
@pytest.mark.parametrize("native_error", [False, True])
def test_invalid_alias_does_not_consume_cuda_release(monkeypatch, path, native_error):
    calls = []

    def release(desc):
        calls.append(desc["ref_counter_offset"])
        if path == "pickle" and len(calls) == 1:
            drop()  # Re-entry must not release the remaining alias.
        if native_error:
            raise RuntimeError("counter update outcome unknown")

    monkeypatch.setattr(SharedTensorContainer, "release_dict", staticmethod(release))
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS)
    # Both traversal orders encounter an invalid alias before the valid pair.
    for index in range(4):
        item = mm.embedding_items.add().handle
        item.CopyFrom(encode_external_tensor_handle(_cuda_handle()))
        item.request_export_index = index
        if index in (0, 3):
            item.byte_size += 1

    req = _request(cast(MultimodalParams, mm))
    if path == "decode":
        msg = encode_generation_requests([_request()], strict=True)
        msg.submit_batch.requests[0].mm.CopyFrom(mm)
        queue = _Queue()
        raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
        (error,) = worker_decode_raw_frame(raw, queue.hmac_key)
        assert isinstance(error, ErrorResponse)
    elif path == "strict":
        with pytest.raises(StrictProtoWireError, match="protocol v1.3"):
            proxy_send_request(_Queue(), req, mode="strict", peer_protocol_minor=2)
    elif path == "pickle":
        from unittest.mock import Mock

        from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

        proxy = SimpleNamespace(
            _request_sender=Mock(), _frontend_postproc_pool=None, _serve_engine_wire_mode="off"
        )
        assert GenerationExecutorProxy._send_request(proxy, req)
        drop = proxy._request_sender.send.call_args.kwargs["on_drop"]
        drop()
        drop()
    else:
        result = ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            mm_embedding_handles=[item.handle for item in mm.embedding_items],
        )
        release_undelivered_response(ZmqStepResponse(89, 89, result=result))
    assert calls == [4]


@pytest.mark.parametrize("invalid_alias", [False, True])
def test_prebuilt_cpu_drop_accounts_for_copies_and_distinct_exports(
    monkeypatch: pytest.MonkeyPatch,
    invalid_alias: bool,
) -> None:
    released = _record_releases(monkeypatch)
    view = torch.ones(2)
    first, second = [SharedTensorContainer.from_tensor(view).dump_to_dict() for _ in range(2)]
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS)
    mm.embedding_items.add().handle.CopyFrom(encode_external_tensor_handle(first))
    if invalid_alias:
        mm.embedding_items[0].handle.byte_size += 1
    dp = DisaggregatedParams(multimodal_embedding_handles=[dict(first), second])
    with pytest.raises(StrictProtoWireError, match="protocol v1.3"):
        proxy_send_request(
            _Queue(), _request(cast(MultimodalParams, mm), dp), mode="strict", peer_protocol_minor=2
        )
    assert sorted(h["trtllm_export_id"] for h in released) == sorted(
        [first["trtllm_export_id"], second["trtllm_export_id"]]
    )


@pytest.mark.parametrize("mode", ["strict", "auto"])
def test_legacy_cpu_copy_rejected_before_transfer(mode, monkeypatch):
    handle = SharedTensorContainer.from_tensor(torch.ones(1)).dump_to_dict()
    handle.pop("trtllm_export_id")
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle, dict(handle)]})
    released = _record_releases(monkeypatch)
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="require trtllm_export_id"):
        proxy_send_request(queue, _request(mm), mode=mode)
    assert not queue.sent
    assert released == [_with_host(handle)]


def test_v1_3_preserves_cpu_export_id_without_layout():
    handle = SharedTensorContainer.from_tensor(torch.ones(1)).dump_to_dict()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    queue = _Queue()
    assert proxy_send_request(queue, _request(mm), mode="strict", peer_protocol_minor=3)
    (raw,) = queue.sent
    _, _, payload = unpack_raw_frame(raw, queue.hmac_key)
    (wire,) = pb.session_pb2.ClientMessage.FromString(payload).submit_batch.requests
    properties = wire.mm.embedding_items[0].handle.metadata.values
    assert properties["trtllm_export_id"].text == handle["trtllm_export_id"]
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    (decoded,) = rebuilt.multimodal_params.embeddings
    assert decoded == _with_host(handle)
    assert "metadata" not in decoded
    rebuilt.multimodal_params.release_handles()


def test_legacy_cpu_index_and_reserved_id_are_preserved():
    handle = SharedTensorContainer.from_tensor(torch.ones(1)).dump_to_dict()
    export_id = handle.pop("trtllm_export_id")
    old = dict(handle, metadata={"trtllm_export_id": export_id})
    decoded = decode_external_tensor_handle(encode_external_tensor_handle(old), for_release=True)
    assert decoded["trtllm_export_id"] == export_id
    assert "metadata" not in decoded
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle, handle]})
    rebuilt, _ = _round_trip(_request(mm))
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    first, second = rebuilt.multimodal_params.embeddings
    assert first is second


@pytest.mark.parametrize("mode", ["wire_rejected", "pickle_drop", "prebuilt_pickle_drop"])
def test_batched_auto_drop_does_not_replay_or_leak_cpu_exports(monkeypatch, mode):
    from queue import Queue
    from unittest.mock import Mock

    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy, _RequestSender

    class FailingQueue(_Queue):
        def put(self, batch):
            raise OSError("lost worker")

    queue = FailingQueue()
    errors = Queue()
    rejected = mode == "wire_rejected"
    if not rejected:
        queue.hmac_key = b""
    sender = _RequestSender(queue, errors, "auto", max_pending=0 if rejected else None)
    send = Mock(wraps=sender.send)
    monkeypatch.setattr(sender, "send", send)
    proxy = SimpleNamespace(
        _request_sender=sender,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="auto",
        request_queue=queue,
        peer_protocol_minor=4,
    )
    released = _record_releases(monkeypatch)
    tensor = torch.ones(2)
    first, second = [SharedTensorContainer.from_tensor(tensor).dump_to_dict() for _ in range(2)]
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [first, dict(first), second]})
    if mode == "prebuilt_pickle_drop":
        wire = encode_generation_requests([_request(mm)], strict=True).submit_batch.requests[0]
        mm = cast(MultimodalParams, wire.mm)
    try:
        assert GenerationExecutorProxy._send_request(proxy, _request(mm)) is not rejected
    finally:
        sender.close(timeout=5)
    # A capacity rejection has already run the frame's on_drop. Never retry via pickle.
    send.assert_called_once()
    if not rejected:
        assert str(errors.get_nowait()) == "lost worker"
        assert get_global_wire_stats()["pickle_fallbacks"] == 1
        reset_global_wire_stats()
    ids = [h["trtllm_export_id"] for h in released]
    assert sorted(ids) == sorted([first["trtllm_export_id"], second["trtllm_export_id"]])
    send.call_args.kwargs["on_drop"]()
    assert [h["trtllm_export_id"] for h in released] == ids


def test_process_local_descriptor_round_trip() -> None:
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    wire = encode_external_tensor_handle(handle)
    assert wire.WhichOneof("transport") == "local"
    restored = decode_external_tensor_handle(wire)
    assert restored == _with_host(handle)
    assert SharedTensorContainer.from_dict(restored).get_local_view() is tensor


@pytest.mark.parametrize(
    ("updates", "error", "message"),
    [
        ({"expires_at_unix_ms": 1}, ValueError, "expired"),
        ({"storage_handle": _b64(b"x" * 4097)}, ValueError, "storage or reference"),
        ({"ref_counter_handle": ""}, ValueError, "storage or reference"),
        ({"ref_counter_offset": -1}, TypeError, "ref_counter_offset"),
        ({"ref_counter_offset": 10000}, ValueError, "ref_counter_offset"),
        ({"storage_offset_bytes": 2**63 - 1}, ValueError, "native bounds"),
        ({"event_handle": _b64(b"short")}, ValueError, "event handle"),
        ({"metadata": {"nested": object()}}, TypeError, "metadata value"),
        ({"event_handle": "!!!"}, ValueError, "base64"),
        ({"storage_device": -1}, TypeError, "storage_device"),
        ({"tensor_offset": 200}, ValueError, "exceeds its storage"),
        ({"event_sync_required": "True"}, TypeError, "must be a bool"),
        ({"host_id": "a-different-host"}, ValueError, "another host"),
        ({"device_uuid": "invalid-uuid"}, ValueError, "device_uuid"),
        ({"extra": object()}, TypeError, "missing external tensor handle fields"),
    ],
)
def test_invalid_external_tensor_rejected(
    updates: dict, error: type[Exception], message: str
) -> None:
    handle = {**_cuda_handle(), **updates}
    dp = DisaggregatedParams(request_type="context_only", mrope_position_ids_handle=handle)
    with pytest.raises(error, match=message):
        encode_generation_requests([_request(dp=dp)], strict=True)
    with pytest.raises(StrictProtoWireError, match=message):
        proxy_send_request(_Queue(), _request(dp=dp), mode="strict")


def test_external_tensor_host_and_expiration_checked_on_receive() -> None:
    handle = {**_cuda_handle(), "host_id": socket.gethostname(), "device_uuid": "GPU-" + "1" * 32}
    wire = encode_external_tensor_handle(handle)
    assert decode_external_tensor_handle(wire) == handle
    wire.cuda_ipc.host_id = "other-host"
    with pytest.raises(ValueError, match="another host"):
        decode_external_tensor_handle(wire)
    wire.cuda_ipc.host_id = socket.gethostname()
    wire.expires_at_unix_ms = 1
    with pytest.raises(ValueError, match="expired"):
        decode_external_tensor_handle(wire)


def test_vlm_processed_inputs_preserve_nested_pod_types() -> None:
    data = {
        "image": {
            "pixel_values": [torch.ones((2, 4)), torch.zeros((3, 4))],
            "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 3]]),
            "vision_normalization": {"factor": 0.5, "channels": (1, 2, 3), "optional": None},
            "flags": [True, False],
            "sizes": [5, 6],
            "tags": ["a", "b"],
            "mixed": [2**53 + 1, 0.5, None, {"inner": (torch.arange(2), {})}],
            "float_list": [0.5, 1.0],
            "transport_cfg": {"transport": "nixl", "enabled": True},
            "empty": {},
        },
        "mrope_config": {"position_deltas": None},
    }
    rebuilt, wire = _round_trip(_request(MultimodalParams(multimodal_data=data)))
    assert wire.mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    _assert_payload(rebuilt.multimodal_params.multimodal_data, data)


def test_legacy_precomputed_embedding_and_flat_list_decode() -> None:
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED)
    mm.embeddings.add(
        item_index=1,
        tensor=pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_U8, shape=[2], inline_bytes=b"cd"),
    )
    mm.embeddings.add(
        item_index=0,
        tensor=pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_U8, shape=[2], inline_bytes=b"ab"),
    )
    mm.model_inputs.add(path="image.flags.__list__.0", bool_value=True)
    mm.model_inputs.add(path="image.flags.__list__.1", bool_value=False)
    msg = encode_generation_requests([_request()])
    req = msg.submit_batch.requests[0]
    req.mm.CopyFrom(mm)
    entries = decode_request_proto(req).mm["embeddings"]
    assert [e["item_index"] for e in entries] == [0, 1]
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)
    _assert_payload(
        rebuilt.multimodal_params.embeddings,
        [torch.tensor([97, 98], dtype=torch.uint8), torch.tensor([99, 100], dtype=torch.uint8)],
    )
    assert rebuilt.multimodal_params.multimodal_data["image"] == {"flags": [True, False]}


@pytest.mark.parametrize(
    ("indices", "item_count", "item_ref_count"),
    [
        ([3], 0, 0),  # leading gap (0, 1, 2 missing)
        ([0, 2], 0, 0),  # interior gap (1 missing)
        ([0], 2, 0),  # trailing gap via items (item 1 missing)
        ([0], 0, 2),  # trailing gap via item_refs (item 1 missing)
    ],
)
def test_legacy_precomputed_embedding_with_missing_items_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    indices: list[int],
    item_count: int,
    item_ref_count: int,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED)
    for idx in range(item_count):
        mm.items.add(hash=struct.pack("<i", idx + 1), position=idx, length=1)
    for idx in range(item_ref_count):
        mm.item_metadata.item_refs.add(modality="image", index=idx)
    for idx in indices:
        mm.embeddings.add(
            item_index=idx,
            tensor=pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_U8, shape=[2], inline_bytes=b"ab"
            ),
        )
    cuda_handle = _cuda_handle()
    mm.model_inputs.add(path="image.pixel_values").external_tensor.CopyFrom(
        encode_external_tensor_handle(cuda_handle)
    )
    msg = encode_generation_requests([_request()])
    msg.submit_batch.requests[0].mm.CopyFrom(mm)
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "missing items" in err.error_msg
    assert len(released) == 1
    assert released[0]["storage_handle"] == cuda_handle["storage_handle"]


@pytest.mark.parametrize("value", [Image.new("RGB", (1, 1)), lambda: None, object()])
def test_vlm_unserializable_objects_are_rejected(value: object) -> None:
    req = _request(MultimodalParams(multimodal_data={"image": {"value": [value]}}))
    with pytest.raises(TypeError, match="Unsupported model_input value"):
        encode_generation_requests([req], strict=True)


@pytest.mark.parametrize("minor", [1, 2])
def test_legacy_peer_rejects_new_multimodal_fields_before_send(minor: int) -> None:
    req = _request(MultimodalParams(multimodal_data={"image": {"optional": None}}))
    queue = _Queue()
    with pytest.raises(
        StrictProtoWireError, match="multimodal features that require protocol v1.3"
    ):
        proxy_send_request(queue, req, mode="strict", peer_protocol_minor=minor)
    assert queue.sent == []


def test_generation_only_request_preserves_mrope_handles_alongside_handoff() -> None:
    ids_handle = _cuda_handle()
    deltas_handle = _cuda_handle()
    deltas_handle["storage_handle"] = base64.b64encode(b"\x04d" + bytes(range(64))).decode("ascii")
    mm = MultimodalParams(
        multimodal_data={
            "mrope_config": {
                "mrope_position_ids": ids_handle,
                "mrope_position_deltas": deltas_handle,
            }
        }
    )
    dp = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=2**40,
        ctx_info_endpoint="context.example:1234",
        opaque_state=b"kv-handoff",
        first_gen_tokens=[99],
        mrope_position_ids_handle=ids_handle,
        mrope_position_deltas_handle=deltas_handle,
    )
    rebuilt, wire = _round_trip(_request(mm=mm, dp=dp))
    assert wire.disagg.HasField("handoff")
    expected_dp = DisaggregatedParams(
        request_type=dp.request_type,
        disagg_request_id=dp.disagg_request_id,
        ctx_info_endpoint=dp.ctx_info_endpoint,
        opaque_state=dp.opaque_state,
        first_gen_tokens=dp.first_gen_tokens,
        mrope_position_ids_handle=_with_host(ids_handle),
        mrope_position_deltas_handle=_with_host(deltas_handle),
    )
    assert rebuilt.disaggregated_params == expected_dp
    mrope_cfg = rebuilt.multimodal_params.multimodal_data["mrope_config"]
    assert mrope_cfg["mrope_position_ids"] is rebuilt.disaggregated_params.mrope_position_ids_handle
    assert (
        mrope_cfg["mrope_position_deltas"]
        is rebuilt.disaggregated_params.mrope_position_deltas_handle
    )


def test_preprocessed_shared_storage_stays_external_until_worker_admission() -> None:
    image_tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    mm = MultimodalParams(multimodal_data={"image": {"pixel_values": image_tensor}})
    mm.to_handle("multimodal_data")
    rebuilt, wire = _round_trip(_request(mm))
    (pixel_values,) = wire.mm.model_inputs
    assert pixel_values.path == "image.pixel_values"
    assert pixel_values.external_tensor.shm_or_blob.HasField("torch_shm")
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    torch.testing.assert_close(
        rebuilt.multimodal_params.multimodal_data["image"]["pixel_values"], image_tensor
    )


@pytest.mark.parametrize("minor", [1, 2])
def test_legacy_peer_receives_flat_lists_and_generation_only_layout(minor: int) -> None:
    data = {
        "image": {
            "flags": [True, False],
            "tags": ["a", "b"],
            "mixed": [2**53 + 1, 0.5],
            "pixels": [torch.ones(2), torch.zeros(3)],
        }
    }
    params = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=7,
        first_gen_tokens=[10],
        multimodal_positions=[1],
        multimodal_lengths=[2],
    )
    queue = _Queue()
    assert proxy_send_request(
        queue,
        _request(MultimodalParams(multimodal_data=data), params),
        mode="strict",
        peer_protocol_minor=minor,
    )
    (raw,) = queue.sent
    _, _, payload = unpack_raw_frame(raw, queue.hmac_key)
    (wire,) = pb.session_pb2.ClientMessage.FromString(payload).submit_batch.requests
    assert not wire.accepts_external_tensor_results
    assert not wire.mm.HasField("disagg_prompt_offsets")
    assert not wire.mm.HasField("disagg_token_lengths")
    assert {entry.path for entry in wire.mm.model_inputs} == {
        f"image.{key}.__list__.{index}" for key in data["image"] for index in range(2)
    }
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert rebuilt.disaggregated_params == params
    _assert_payload(rebuilt.multimodal_params.multimodal_data, data)


def test_result_requires_frontend_opt_in_and_releases_rejected_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    queue = _Queue()
    worker = _publishing_worker(queue, {90})
    responses = [
        ZmqStepResponse(
            89,
            89,
            result=ZmqStepResult(
                output_token_ids=[[]],
                is_final=True,
                is_request_done=True,
                mm_embedding_handles=[handle],
            ),
        ),
        ZmqStepResponse(90, 90, result=ZmqStepResult(output_token_ids=[[41]], is_final=True)),
    ]
    assert worker_publish_responses(worker, responses, mode="strict")
    rejected, sibling = proxy_decode_raw_frame(queue.sent[0], queue.hmac_key)
    assert "frontend did not opt in" in rejected.error_msg
    assert isinstance(sibling, ZmqStepResponse)
    assert sibling.result.output_token_ids == [[41]]
    assert released == [_with_host(handle)]


def test_strict_send_reclaims_exports_on_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(
        dp=DisaggregatedParams(
            request_type="generation_only", multimodal_embedding_handles=[handle]
        )
    )
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="require protocol v1.3"):
        proxy_send_request(queue, req, mode="strict", peer_protocol_minor=2)
    assert queue.sent == []
    assert released == [_with_host(handle)]


def test_auto_downgrade_preserves_exports_for_pickle(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(
        dp=DisaggregatedParams(
            request_type="generation_only", multimodal_embedding_handles=[handle]
        )
    )
    released = _record_releases(monkeypatch)
    queue = _Queue()
    assert not proxy_send_request(queue, req, mode="auto", peer_protocol_minor=2)
    assert queue.sent == []
    assert released == []
    torch.testing.assert_close(
        SharedTensorContainer.from_dict(handle).get_local_view(), torch.ones(2)
    )
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    reset_global_wire_stats()


@pytest.mark.parametrize("mode", ["off", "auto", "strict"])
def test_ipc_submit_rejects_and_releases_local_handle(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    cpu_embed = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    released = _record_releases(monkeypatch) if mode == "strict" else None
    req = _request(
        dp=DisaggregatedParams(
            request_type="context_only",
            mrope_position_ids_handle=handle,
            multimodal_embedding_handles=[cpu_embed],
        )
    )
    queue = _Queue()
    if mode == "strict":
        with pytest.raises(StrictProtoWireError, match="across processes"):
            proxy_send_request(queue, req, mode=mode)
        assert queue.sent == []
        assert released is not None
        assert (
            len([e for e in released if e.get("storage_handle") == cpu_embed["storage_handle"]])
            == 1
        )
        assert len([e for e in released if e.get("local_token") == handle["local_token"]]) == 1
    else:
        assert proxy_send_request(queue, req, mode=mode) is False
        assert queue.sent == []
        assert SharedTensorContainer.from_dict(handle).get_local_view() is tensor
        SharedTensorContainer.release_dict(cpu_embed)
        reset_global_wire_stats()


def test_local_handle_requires_the_producer_pid() -> None:
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    wire = encode_external_tensor_handle(handle)
    wire.local.producer_pid += 1
    with pytest.raises(ValueError, match="another process"):
        decode_external_tensor_handle(wire)
    SharedTensorContainer.release_dict(handle)


def test_host_required_on_wire_and_cuda_uuid_resolves_importer_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = _cuda_handle()
    wire = encode_external_tensor_handle(handle)
    wire.cuda_ipc.ClearField("host_id")
    with pytest.raises(ValueError, match="requires a host_id"):
        decode_external_tensor_handle(wire)
    handle["device_uuid"] = "GPU-46c489de-896e-42d5-9571-5d177c7c2ffa"
    other = "GPU-05f9ee39-3a88-4e4a-8938-ac4e4c347419"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid=[handle["device_uuid"], other][index]),
    )
    restored = decode_external_tensor_handle(encode_external_tensor_handle(handle))
    assert SharedTensorContainer.from_dict(restored).tensor_handle[6] == 0
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid=other))
    with pytest.raises(ValueError, match="not visible"):
        SharedTensorContainer.from_dict(restored)


@pytest.mark.parametrize("mapping", [False, True])
def test_model_input_pod_cannot_be_imported_as_native_handle(mapping: bool) -> None:
    req = _request()
    msg = encode_generation_requests([req])
    (wire,) = msg.submit_batch.requests
    wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    spoof = {"method_key": 3, "producer_pid": os.getpid(), "local_token": 123}
    if mapping:
        entries = wire.mm.model_inputs.add(path="image.spoof").mapping.entries
        path_prefix = ""
    else:
        entries = wire.mm.model_inputs
        path_prefix = "image.spoof."
    for key, value in spoof.items():
        entries.add(path=path_prefix + key, i64_value=value)
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    assert rebuilt.multimodal_params.multimodal_data["image"]["spoof"] == spoof


def _record_releases(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    released = []
    release = SharedTensorContainer.release_dict

    def record(handle):
        release(handle)
        released.append(handle)

    monkeypatch.setattr(SharedTensorContainer, "release_dict", staticmethod(record))
    return released


def test_undelivered_zmq_result_releases_all_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    handles = [
        SharedTensorContainer.from_tensor(torch.full((2,), value)).dump_to_dict()
        for value in range(3)
    ]
    result = ZmqStepResult(
        output_token_ids=[[]],
        is_final=True,
        mm_embedding_handles=handles[:1],
        mrope_position_ids_handle=handles[1],
        mrope_position_deltas_handle=handles[2],
    )
    frame = encode_step_responses([ZmqStepResponse(89, 89, result=result)], frame_seq=3)
    (decoded,) = decode_step_frame(frame)
    release_undelivered_response(decoded)
    assert {handle["storage_handle"] for handle in released} == {
        handle["storage_handle"] for handle in handles
    }
    assert len(released) == 3


@pytest.mark.parametrize("malformation", ["runtime", "disagg"])
def test_malformed_multimodal_request_does_not_abort_batch(
    malformation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    bad = _request()
    good = _request(request_id=90)
    msg = encode_generation_requests([bad, good])
    wire = msg.submit_batch.requests[0]
    if malformation == "runtime":
        wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
        descriptor = encode_external_tensor_handle(handle)
        descriptor.request_export_index = 0
        wire.mm.model_inputs.add(path="image.pixels").external_tensor.CopyFrom(descriptor)
        wire.mm.disagg_embedding_handles.append(descriptor)
        wire.mm.runtime.chunk_end_pos = 2
        wire.mm.runtime.embed_mask_cumsum.CopyFrom(
            pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_I32, shape=[1], inline_bytes=bytes(4))
        )
        error = "cumsum length"
    else:
        wire.mm.disagg_embedding_handles.append(encode_external_tensor_handle(handle))
        wire.mm.multimodal_hashes.extend([bytes(32)] * 2)
        error = "must have the same length"
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    rejected, sibling = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rejected, ErrorResponse)
    assert error in rejected.error_msg
    assert isinstance(sibling, GenerationRequest) and sibling.id == good.id
    assert released == [_with_host(handle)]


def test_expired_result_is_isolated_and_reclaims_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    now_ms = [1_700_000_000_000]
    monkeypatch.setattr(time, "time_ns", lambda: now_ms[0] * 1_000_000)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    handle["expires_at_unix_ms"] = now_ms[0] + 10000
    results = [
        ZmqStepResponse(
            89,
            89,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[handle]
            ),
        ),
        ZmqStepResponse(90, 90, result=ZmqStepResult(output_token_ids=[[41]], is_final=True)),
    ]
    frame = encode_step_responses(results, frame_seq=7)
    now_ms[0] = handle["expires_at_unix_ms"]
    rejected, sibling = decode_step_frame(frame)
    assert rejected.has_error() and "has expired" in rejected.error_msg
    assert sibling.result.output_token_ids == [[41]]
    assert released == [_with_host(handle)]


def test_repeated_embedding_index_materializes_once_even_in_tuples() -> None:
    tensor = torch.ones(2)
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle, (handle,)]})
    rebuilt, wire = _round_trip(_request(mm))
    assert len(wire.mm.embedding_items) == 1
    refs = wire.mm.embedding_structure.sequence.values
    assert refs[0].embedding_index == refs[1].sequence.values[0].embedding_index
    first, (second,) = rebuilt.multimodal_params.embeddings
    assert first is second
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    first, (second,) = rebuilt.multimodal_params.embeddings
    assert first is second
    torch.testing.assert_close(first, tensor)
    # Re-exporting locally on a verified-only instance keeps provenance for to_tensor/release_handles.
    rebuilt.multimodal_params.to_handle("multimodal_data")
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    torch.testing.assert_close(rebuilt.multimodal_params.embeddings[0], tensor)
    rebuilt.multimodal_params.to_handle("multimodal_data")
    rebuilt.multimodal_params.release_handles()
    assert rebuilt.multimodal_params.embeddings == [None, (None,)]
    rebuilt.multimodal_params.multimodal_data["multimodal_embedding"] = [tensor, (tensor,)]
    rebuilt.multimodal_params.to_device("multimodal_data", "meta")
    first, (second,) = rebuilt.multimodal_params.embeddings
    assert first.device.type == second.device.type == "meta"


def test_embedding_expiry_is_rechecked_at_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    now_ms = [1_700_000_000_000]
    monkeypatch.setattr(time, "time_ns", lambda: now_ms[0] * 1_000_000)
    valid = SharedTensorContainer.from_tensor(torch.full((2,), 3.0)).dump_to_dict()
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    other = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    handle["expires_at_unix_ms"] = now_ms[0] + 10000
    rebuilt, _ = _round_trip(
        _request(
            MultimodalParams(
                multimodal_data={"multimodal_embedding": (valid, handle, other, valid, handle)}
            )
        )
    )
    now_ms[0] = handle["expires_at_unix_ms"]
    with pytest.raises(RuntimeError, match="has expired"):
        rebuilt.multimodal_params.to_tensor("multimodal_data")
    assert {entry["storage_handle"] for entry in released} == {
        handle["storage_handle"],
        other["storage_handle"],
    }
    assert valid["storage_handle"] not in {entry["storage_handle"] for entry in released}
    assert len(released) == 2


def test_cuda_uuid_failure_precedes_reduce_tensor(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import torch.multiprocessing.reductions as reductions

    reduced: list[object] = []
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: reduced.append(t))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: (_ for _ in ()).throw(RuntimeError("cuda props failed")),
    )
    fake_cuda_tensor = types.SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="cuda props failed"):
        SharedTensorContainer.from_tensor(fake_cuda_tensor)
    assert reduced == []


def test_unknown_multimodal_mode_isolated_as_request_error() -> None:
    bad = _request(MultimodalParams(multimodal_data={"image": {"x": [1]}}), request_id=301)
    good = _request(request_id=302)
    msg = encode_generation_requests([bad, good])
    msg.submit_batch.requests[0].mm.mode = 99
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    rejected, sibling = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rejected, ErrorResponse)
    assert "Unsupported multimodal mode" in rejected.error_msg
    assert isinstance(sibling, GenerationRequest) and sibling.id == good.id


def test_v1_3_numpy_model_input_falls_back_in_auto_and_rejects_in_strict() -> None:
    import numpy as np

    req = _request(
        MultimodalParams(multimodal_data={"image": {"extra": np.array([1, 2], dtype=np.int32)}})
    )
    queue = _Queue()
    reset_global_wire_stats()
    assert proxy_send_request(queue, req, mode="auto") is False
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(queue, req, mode="strict")
    reset_global_wire_stats()


def test_v1_2_peer_accepts_preprocessed_cpu_handle_in_strict_mode() -> None:
    src = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    mm = MultimodalParams(multimodal_data={"image": {"pixel_values": src.clone()}})
    mm.to_handle("multimodal_data")
    # Alias the same CPU handle across two paths to verify legacy materialization consumes it once.
    handle = mm.multimodal_data["image"]["pixel_values"]
    mm.multimodal_data["image"]["pixel_values_alias"] = dict(handle)
    req = _request(mm, request_id=401)
    queue = _Queue()
    assert proxy_send_request(queue, req, mode="strict", peer_protocol_minor=2) is True
    (raw,) = queue.sent
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)
    torch.testing.assert_close(
        rebuilt.multimodal_params.multimodal_data["image"]["pixel_values"], src
    )
    torch.testing.assert_close(
        rebuilt.multimodal_params.multimodal_data["image"]["pixel_values_alias"], src
    )


def test_v1_2_strict_declined_send_reclaims_reexported_cpu_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DecliningSender:
        def send(self, _frame: object, **_kwargs: object) -> bool:
            return False

    released = _record_releases(monkeypatch)
    src = torch.arange(4, dtype=torch.float32)
    mm = MultimodalParams(multimodal_data={"image": {"pixel_values": src.clone()}})
    mm.to_handle("multimodal_data")
    req = _request(mm, request_id=501)
    queue = _Queue()
    assert (
        proxy_send_request(
            queue,
            req,
            mode="strict",
            request_sender=_DecliningSender(),
            peer_protocol_minor=2,
        )
        is False
    )
    assert len(released) == 1


def test_get_local_view_failure_does_not_double_release_consumed_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    consumed = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    untouched = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    orig_from_dict = SharedTensorContainer.from_dict

    def _failing_view(d: dict) -> SharedTensorContainer:
        c = orig_from_dict(d)
        if d.get("storage_handle") == consumed["storage_handle"]:
            c.get_local_view = lambda: (_ for _ in ()).throw(RuntimeError("bad view"))
        return c

    monkeypatch.setattr(SharedTensorContainer, "from_dict", staticmethod(_failing_view))
    mm = MultimodalParams(
        multimodal_data={
            "multimodal_embedding": [consumed, dict(consumed), untouched, dict(untouched)]
        }
    )
    with pytest.raises(RuntimeError, match="bad view"):
        mm.to_tensor("multimodal_data")
    assert {entry["storage_handle"] for entry in released} == {untouched["storage_handle"]}
    assert len(released) == 1


def test_v1_2_async_on_drop_reclaims_reexported_cpu_handles_in_auto_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _AsyncDropSender:
        def __init__(self) -> None:
            self.on_drop = None

        def send(self, _frame: object, *, on_drop=None, **_kwargs: object) -> bool:
            self.on_drop = on_drop
            return True

    released = _record_releases(monkeypatch)
    src = torch.arange(4, dtype=torch.float32)
    mm = MultimodalParams(multimodal_data={"image": {"pixel_values": src.clone()}})
    mm.to_handle("multimodal_data")
    req = _request(mm, request_id=502)
    sender = _AsyncDropSender()
    queue = _Queue()
    assert (
        proxy_send_request(queue, req, mode="auto", request_sender=sender, peer_protocol_minor=2)
        is True
    )
    assert sender.on_drop is not None
    assert released == []
    sender.on_drop()
    assert len(released) == 1


@pytest.mark.parametrize("mode", ["strict", "auto"])
def test_v1_2_legacy_get_local_view_failure_does_not_double_release_consumed_handle(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    released = _record_releases(monkeypatch)
    consumed = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    untouched = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    consumed_key = consumed["storage_handle"]
    untouched_key = untouched["storage_handle"]
    orig_from_dict = SharedTensorContainer.from_dict

    def _failing_view(d: dict) -> SharedTensorContainer:
        c = orig_from_dict(d)
        if d.get("storage_handle") == consumed_key:
            c.get_local_view = lambda: (_ for _ in ()).throw(RuntimeError("bad legacy view"))
        return c

    monkeypatch.setattr(SharedTensorContainer, "from_dict", staticmethod(_failing_view))
    req = _request(
        MultimodalParams(
            multimodal_data={"image": {"a": consumed, "alias": dict(consumed), "b": untouched}}
        ),
        request_id=503,
    )
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="bad legacy view"):
        proxy_send_request(queue, req, mode=mode, peer_protocol_minor=2)
    assert {entry["storage_handle"] for entry in released} == {untouched_key}
    assert len(released) == 1


@pytest.mark.parametrize("exc_cls", [RuntimeError, KeyError])
def test_v1_2_auto_rollback_reexport_failure_blocks_pickle_and_releases_siblings(
    exc_cls: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _DecliningSender:
        def send(self, _frame: object, **_kwargs: object) -> bool:
            return False

    released = _record_releases(monkeypatch)
    h1 = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    h2 = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    h3 = SharedTensorContainer.from_tensor(torch.full((2,), 2.0)).dump_to_dict()
    orig_from_tensor = SharedTensorContainer.from_tensor
    calls = [0]

    def _fail_middle_reexport(tensor: torch.Tensor, **kwargs: object) -> SharedTensorContainer:
        calls[0] += 1
        if calls[0] == 2:
            raise exc_cls("reexport failed")
        return orig_from_tensor(tensor, **kwargs)

    monkeypatch.setattr(SharedTensorContainer, "from_tensor", staticmethod(_fail_middle_reexport))
    req = _request(
        MultimodalParams(multimodal_data={"image": {"a": h1, "b": h2, "c": h3}}),
        request_id=504,
    )
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="reexport failed"):
        proxy_send_request(
            queue,
            req,
            mode="auto",
            request_sender=_DecliningSender(),
            peer_protocol_minor=2,
        )
    assert calls[0] == 3
    assert len(released) == 2


def test_base_worker_submit_failure_releases_unopened_multimodal_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.base_worker import BaseWorker

    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": [handle]}), request_id=601
    )

    class _FakeWorker(BaseWorker):
        enable_postprocess_parallel = False

        def _handle_background_error(self) -> None:
            return None

    worker = _FakeWorker.__new__(_FakeWorker)
    worker.doing_shutdown = True
    worker.start = lambda: None
    worker.rank = 0
    worker.proxy_holds_results = True
    worker.postproc_queues = None
    worker._get_logprob_params = lambda _req: None
    worker._results = {}
    worker._client_id_to_request_id = {}
    worker._wire_request_origins = {}
    worker._wire_external_tensor_result_clients = set()
    worker._get_next_client_id = lambda: 601
    worker._enqueue_request = lambda _req: (_ for _ in ()).throw(
        ValueError("prompt exceeds max_seq_len")
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        worker.submit(req)
    assert released == [handle]

    # Disaggregated-only context request (multimodal_params=None) also releases exports on failure.
    released.clear()
    dp_handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    dp_req = _request(
        dp=DisaggregatedParams(
            request_type="context_only", multimodal_embedding_handles=[dp_handle]
        ),
        request_id=602,
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        worker.submit(dp_req)
    assert released == [_with_host(dp_handle)]

    # Aliased handle in both multimodal_params and disaggregated_params is released exactly once.
    released.clear()
    shared = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    alias_req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": [shared]}),
        dp=DisaggregatedParams(request_type="context_only", multimodal_embedding_handles=[shared]),
        request_id=603,
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        worker.submit(alias_req)
    assert released == [shared]

    # When to_tensor() consumes an aliased handle before enqueue fails, dp must not double-release.
    released.clear()
    consumed = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    consumed_req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": [consumed]}),
        dp=DisaggregatedParams(
            request_type="context_only", multimodal_embedding_handles=[dict(consumed)]
        ),
        request_id=604,
    )

    def _enqueue_after_to_tensor(r: GenerationRequest) -> int:
        assert r.multimodal_params is not None
        r.multimodal_params.to_tensor("multimodal_data")
        raise ValueError("engine enqueue boom")

    worker._enqueue_request = _enqueue_after_to_tensor
    with pytest.raises(ValueError, match="engine enqueue boom"):
        worker.submit(consumed_req)
    assert released == []

    # The worker consumes attached inputs and discards only the surplus increment.
    view = torch.ones(2)
    used, spare = [SharedTensorContainer.from_tensor(view).dump_to_dict() for _ in range(2)]
    req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": [used, dict(used)]}),
        dp=DisaggregatedParams(multimodal_embedding_handles=[dict(used), spare]),
        request_id=605,
    )

    def enqueue(r: GenerationRequest) -> int:
        r.multimodal_params.to_tensor("multimodal_data")
        a, b = r.multimodal_params.embeddings
        assert a is b
        return 99

    worker._enqueue_request = enqueue
    worker.submit(req)
    assert released == [_with_host(spare)]


def test_local_handle_in_multimodal_embedding_materializes_by_value() -> None:
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    proto_handle = encode_external_tensor_handle(handle)
    mm = MultimodalParams(
        multimodal_data={"multimodal_embedding": [handle, dict(handle), proto_handle]}
    )
    rebuilt, wire = _round_trip(_request(mm, request_id=602))
    assert len(wire.mm.embedding_items) == 1
    assert wire.mm.embedding_items[0].WhichOneof("payload") == "tensor"
    first, second, third = rebuilt.multimodal_params.embeddings
    assert first is second is third
    torch.testing.assert_close(first, tensor)

    # Verify rollback restores the local token when send is declined.
    class _DecliningSender:
        def send(self, _frame: object, **_kwargs: object) -> bool:
            return False

    tensor2 = torch.full((2, 2), 7.0)
    handle2 = SharedTensorContainer.from_tensor(tensor2, local=True).dump_to_dict()
    mm2 = MultimodalParams(multimodal_data={"multimodal_embedding": [handle2, dict(handle2)]})
    queue = _Queue()
    assert (
        proxy_send_request(
            queue, _request(mm2, request_id=604), mode="auto", request_sender=_DecliningSender()
        )
        is False
    )
    assert SharedTensorContainer.from_dict(handle2).get_local_view() is tensor2

    # Verify async on_drop restores the local token back into the same-process registry.
    class _AsyncDropSender:
        def __init__(self) -> None:
            self.on_drop = None

        def send(self, _frame: object, *, on_drop=None, **_kwargs: object) -> bool:
            self.on_drop = on_drop
            return True

    tensor3 = torch.full((2, 2), 9.0)
    handle3 = SharedTensorContainer.from_tensor(tensor3, local=True).dump_to_dict()
    mm3 = MultimodalParams(multimodal_data={"multimodal_embedding": [handle3, dict(handle3)]})
    async_sender = _AsyncDropSender()
    assert (
        proxy_send_request(
            queue, _request(mm3, request_id=605), mode="auto", request_sender=async_sender
        )
        is True
    )
    assert async_sender.on_drop is not None
    async_sender.on_drop()
    assert SharedTensorContainer.from_dict(handle3).get_local_view() is tensor3

    # Verify strict encode failure releases rolled-back local token while auto preserves it.
    tensor4 = torch.full((2, 2), 11.0)
    handle4 = SharedTensorContainer.from_tensor(tensor4, local=True).dump_to_dict()
    bad_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle4, object()]})
    assert proxy_send_request(queue, _request(bad_mm, request_id=606), mode="auto") is False
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(queue, _request(bad_mm, request_id=607), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(handle4).get_local_view()

    # Verify a stale sibling local handle raises StrictProtoWireError and reclaims the valid one.
    tensor5 = torch.full((2, 2), 13.0)
    valid5 = SharedTensorContainer.from_tensor(tensor5, local=True).dump_to_dict()
    stale5 = SharedTensorContainer.from_tensor(torch.ones(2), local=True).dump_to_dict()
    SharedTensorContainer.release_dict(stale5)
    stale_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [valid5, stale5]})
    with pytest.raises(StrictProtoWireError, match="missing from same-process registry"):
        proxy_send_request(queue, _request(stale_mm, request_id=608), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(valid5).get_local_view()

    # Verify a malformed local handle (missing producer_pid) does not bypass cleanup or crash off/auto.
    tensor6 = torch.full((2, 2), 15.0)
    valid6 = SharedTensorContainer.from_tensor(tensor6, local=True).dump_to_dict()
    malformed6 = {"method_key": valid6["method_key"], "local_token": valid6["local_token"] + 1}
    bad_local_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [valid6, malformed6]})
    assert proxy_send_request(queue, _request(bad_local_mm, request_id=609), mode="off") is False
    assert proxy_send_request(queue, _request(bad_local_mm, request_id=610), mode="auto") is False
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(queue, _request(bad_local_mm, request_id=611), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(valid6).get_local_view()

    # Verify a malformed local handle missing local_token is rejected (not sent as POD mapping).
    missing_tok = {"method_key": valid6["method_key"], "producer_pid": valid6["producer_pid"]}
    missing_tok_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [missing_tok]})
    assert proxy_send_request(queue, _request(missing_tok_mm, request_id=612), mode="auto") is False
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(queue, _request(missing_tok_mm, request_id=613), mode="strict")

    # Verify malformed/expired copies of a valid local handle are validated before dedup
    # (without shadowing the valid handle during strict cleanup or bypassing auto fallback).
    tensor7 = torch.full((2, 2), 17.0)
    valid7 = SharedTensorContainer.from_tensor(tensor7, local=True).dump_to_dict()
    extra_field7 = {**valid7, "unexpected": 1}
    shadow_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [valid7, extra_field7]})
    assert proxy_send_request(queue, _request(shadow_mm, request_id=614), mode="auto") is False
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(queue, _request(shadow_mm, request_id=615), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(valid7).get_local_view()

    tensor8 = torch.full((2, 2), 19.0)
    valid8 = SharedTensorContainer.from_tensor(tensor8, local=True).dump_to_dict()
    expired8 = {**valid8, "expires_at_unix_ms": 1}
    expired_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [valid8, expired8]})
    assert proxy_send_request(queue, _request(expired_mm, request_id=616), mode="auto") is False
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError, match="expired"):
        proxy_send_request(queue, _request(expired_mm, request_id=617), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(valid8).get_local_view()

    # Verify v1.2 legacy path also validates local handles before consuming them.
    tensor9 = torch.full((2, 2), 21.0)
    valid9 = SharedTensorContainer.from_tensor(tensor9, local=True).dump_to_dict()
    extra_field9 = {**valid9, "unexpected": 1}
    legacy_bad_mm = MultimodalParams(
        multimodal_data={"multimodal_embedding": [valid9, extra_field9]}
    )
    assert (
        proxy_send_request(
            queue, _request(legacy_bad_mm, request_id=618), mode="auto", peer_protocol_minor=2
        )
        is False
    )
    reset_global_wire_stats()
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(
            queue, _request(legacy_bad_mm, request_id=619), mode="strict", peer_protocol_minor=2
        )
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(valid9).get_local_view()

    for bad_local in (
        {"method_key": valid9["method_key"], "producer_pid": valid9["producer_pid"]},
        {"method_key": valid9["method_key"], "local_token": valid9["local_token"] + 1},
    ):
        direct_bad_mm = MultimodalParams(multimodal_data={"multimodal_embedding": bad_local})
        assert (
            proxy_send_request(
                queue, _request(direct_bad_mm, request_id=620), mode="auto", peer_protocol_minor=2
            )
            is False
        )
        reset_global_wire_stats()
        with pytest.raises(StrictProtoWireError):
            proxy_send_request(
                queue, _request(direct_bad_mm, request_id=621), mode="strict", peer_protocol_minor=2
            )


def test_local_handle_runtime_error_distinguishes_encode_vs_send_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorrt_llm.llmapi.engine_client.zmq_wire as proxy_wire

    # Unexpected RuntimeError during encode reclaims the local token so it does not leak.
    encode_tensor = torch.full((2, 2), 23.0)
    encode_handle = SharedTensorContainer.from_tensor(encode_tensor, local=True).dump_to_dict()
    encode_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [encode_handle]})

    def _boom_encode(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("unexpected encode boom")

    with monkeypatch.context() as mp:
        mp.setattr(proxy_wire, "encode_generation_requests", _boom_encode)
        with pytest.raises(RuntimeError, match="unexpected encode boom"):
            proxy_send_request(_Queue(), _request(encode_mm, request_id=622), mode="strict")
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(encode_handle).get_local_view()

    # Synchronous transport failure after encode preserves the rolled-back local token.
    send_tensor = torch.full((2, 2), 25.0)
    send_handle = SharedTensorContainer.from_tensor(send_tensor, local=True).dump_to_dict()
    send_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [send_handle]})

    class _SyncFailQueue(_Queue):
        def send_raw(self, _data: bytes) -> None:
            raise RuntimeError("sync send boom")

    with pytest.raises(RuntimeError, match="sync send boom"):
        proxy_send_request(_SyncFailQueue(), _request(send_mm, request_id=623), mode="strict")
    assert SharedTensorContainer.from_dict(send_handle).get_local_view() is send_tensor

    # Strict declined send (sent == 0) also preserves the rolled-back local token.
    declined_tensor = torch.full((2, 2), 27.0)
    declined_handle = SharedTensorContainer.from_tensor(declined_tensor, local=True).dump_to_dict()
    declined_mm = MultimodalParams(multimodal_data={"multimodal_embedding": [declined_handle]})

    class _DecliningSender:
        def send(self, _frame: object, **_kwargs: object) -> bool:
            return False

    assert (
        proxy_send_request(
            _Queue(),
            _request(declined_mm, request_id=624),
            mode="strict",
            request_sender=_DecliningSender(),
        )
        is False
    )
    assert SharedTensorContainer.from_dict(declined_handle).get_local_view() is declined_tensor


def test_cuda_release_dict_succeeds_when_gpu_uuid_not_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released_calls: list[tuple[bytes, int, int]] = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        torch.UntypedStorage,
        "_release_ipc_counter",
        staticmethod(lambda h, off, device=0: released_calls.append((h, off, device))),
    )
    handle = _cuda_handle()
    handle["device_uuid"] = "GPU-05f9ee39-3a88-4e4a-8938-ac4e4c347419"
    SharedTensorContainer.release_dict(handle)
    assert len(released_calls) == 1
    assert released_calls[0][2] == handle["storage_device"]


def test_v1_2_peer_accepts_plain_multimodal_embedding_tensor() -> None:
    src = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": src.clone()}), request_id=603
    )
    queue = _Queue()
    assert proxy_send_request(queue, req, mode="strict", peer_protocol_minor=2) is True
    (raw,) = queue.sent
    _, _, payload = unpack_raw_frame(raw, queue.hmac_key)
    msg = pb.session_pb2.ClientMessage()
    msg.ParseFromString(payload)
    assert msg.submit_batch.requests[0].mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)
    torch.testing.assert_close(rebuilt.multimodal_params.embeddings, src)


def test_shared_tensor_dtype_mapping_supports_fp8() -> None:
    from tensorrt_llm._torch.shared_tensor.shared_tensor import str_to_torch_dtype

    if hasattr(torch, "float8_e4m3fn"):
        assert str_to_torch_dtype("torch.float8_e4m3fn") == torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        assert str_to_torch_dtype("torch.float8_e5m2") == torch.float8_e5m2


def test_worker_admission_rejects_disagg_only_embedding_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    dp = DisaggregatedParams(
        request_type="context_and_generation", multimodal_embedding_handles=[handle]
    )
    queue = _Queue()
    assert proxy_send_request(queue, _request(dp=dp, request_id=701), mode="strict") is True
    (raw,) = queue.sent
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "must also be attached to MultimodalParams.embeddings" in err.error_msg
    assert len(released) == 1
    assert released[0]["storage_handle"] == handle["storage_handle"]

    # Same handle attached only to a non-embedding model_input key must still be rejected
    # and released once (deduplicated by request_export_index).
    released.clear()
    wrong_place_handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    mm_wrong = MultimodalParams(multimodal_data={"image": {"pixel_values": wrong_place_handle}})
    dp_wrong = DisaggregatedParams(
        request_type="context_only", multimodal_embedding_handles=[wrong_place_handle]
    )
    queue_wrong = _Queue()
    assert proxy_send_request(
        queue_wrong, _request(mm=mm_wrong, dp=dp_wrong, request_id=702), mode="strict"
    )
    (raw_wrong,) = queue_wrong.sent
    (err_wrong,) = worker_decode_raw_frame(raw_wrong, queue_wrong.hmac_key)
    assert isinstance(err_wrong, ErrorResponse)
    assert "must also be attached to MultimodalParams.embeddings" in err_wrong.error_msg
    assert len(released) == 1
    assert released[0]["storage_handle"] == wrong_place_handle["storage_handle"]

    # Distinct handles where embedding handle is not in MultimodalParams.embeddings release both.
    released.clear()
    embed_handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    pixel_handle = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    mm = MultimodalParams(multimodal_data={"image": {"pixel_values": pixel_handle}})
    dp2 = DisaggregatedParams(
        request_type="context_and_generation", multimodal_embedding_handles=[embed_handle]
    )
    queue2 = _Queue()
    assert proxy_send_request(queue2, _request(mm=mm, dp=dp2, request_id=705), mode="strict")
    (raw2,) = queue2.sent
    (err2,) = worker_decode_raw_frame(raw2, queue2.hmac_key)
    assert isinstance(err2, ErrorResponse)
    assert "must also be attached to MultimodalParams.embeddings" in err2.error_msg
    assert {h["storage_handle"] for h in released} == {
        embed_handle["storage_handle"],
        pixel_handle["storage_handle"],
    }

    # Disagg-only mRoPE handles not attached to mrope_config are also rejected and released.
    released.clear()
    ids_handle = SharedTensorContainer.from_tensor(torch.ones(3)).dump_to_dict()
    deltas_handle = SharedTensorContainer.from_tensor(torch.zeros(3)).dump_to_dict()
    dp_mrope = DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle=ids_handle,
        mrope_position_deltas_handle=deltas_handle,
    )
    queue_mrope = _Queue()
    assert proxy_send_request(queue_mrope, _request(dp=dp_mrope, request_id=706), mode="strict")
    (raw_mrope,) = queue_mrope.sent
    (err_mrope,) = worker_decode_raw_frame(raw_mrope, queue_mrope.hmac_key)
    assert isinstance(err_mrope, ErrorResponse)
    assert "mrope_position_ids_handle" in err_mrope.error_msg
    assert {h["storage_handle"] for h in released} == {
        ids_handle["storage_handle"],
        deltas_handle["storage_handle"],
    }


@pytest.mark.parametrize("transport", ["nixl", "shm_or_blob"])
@pytest.mark.parametrize("location", ["model_inputs", "embeddings", "pod_disguised_mapping"])
def test_worker_admission_rejects_nixl_and_blob_model_inputs(
    transport: str, location: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    released = _record_releases(monkeypatch)
    unsupported = _nixl_handle() if transport == "nixl" else _blob_handle()
    cpu_handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    if location == "pod_disguised_mapping":
        # A peer sending dotted paths that unflatten into a handle-shaped POD dict wrapping a
        # nested unsupported VerifiedTensorHandle must not hide it from worker admission.
        base_req = _request(
            mm=MultimodalParams(multimodal_data={"image": {"pixel_values": cpu_handle}}),
            request_id=703,
        )
        msg = encode_generation_requests([base_req], strict=True)
        wire = msg.submit_batch.requests[0]
        wire.mm.model_inputs.add(path="image.wrapped.method_key").i64_value = 3
        wire.mm.model_inputs.add(path="image.wrapped.producer_pid").i64_value = 123
        wire.mm.model_inputs.add(path="image.wrapped.payload").external_tensor.CopyFrom(
            encode_external_tensor_handle(unsupported)
        )
        decoded = decode_request_proto(wire)
        assert decoded.mm is not None
        queue = _Queue()
        raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
        (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
        assert isinstance(err, ErrorResponse)
        assert f"Unsupported external tensor transport {transport!r}" in err.error_msg
        assert any(h.get("storage_handle") == cpu_handle["storage_handle"] for h in released)
        return

    if location == "model_inputs":
        mm = MultimodalParams(
            multimodal_data={"image": {"pixel_values": [cpu_handle, unsupported]}}
        )
    else:
        mm = MultimodalParams(multimodal_data={"multimodal_embedding": [cpu_handle, unsupported]})
    req = _request(mm=mm, request_id=703)
    msg = encode_generation_requests([req], strict=True)
    decoded = decode_request_proto(msg.submit_batch.requests[0])
    assert decoded.mm is not None

    queue = _Queue()
    assert proxy_send_request(queue, req, mode="strict") is True
    (raw,) = queue.sent
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert f"Unsupported external tensor transport {transport!r}" in err.error_msg
    assert any(h.get("storage_handle") == cpu_handle["storage_handle"] for h in released)


def test_v1_2_peer_omits_has_null_uuids_for_explicit_none_uuids() -> None:
    mm_input = MultimodalInput.from_components([[1] * 8], [1], [3], mm_uuids=[None])
    mm = MultimodalParams(
        multimodal_input=mm_input,
        multimodal_data={"image": {"pixel_values": torch.ones((2, 3), dtype=torch.float32)}},
    )
    req = _request(mm=mm, request_id=704)

    queue_v2 = _Queue()
    assert proxy_send_request(queue_v2, req, mode="strict", peer_protocol_minor=2) is True
    (raw_v2,) = queue_v2.sent
    _, _, payload_v2 = unpack_raw_frame(raw_v2, queue_v2.hmac_key)
    wire_v2 = pb.session_pb2.ClientMessage.FromString(payload_v2).submit_batch.requests[0]
    assert not wire_v2.mm.has_null_uuids
    assert not multimodal_requires_v1_3(wire_v2.mm)
    (rebuilt_v2,) = worker_decode_raw_frame(raw_v2, queue_v2.hmac_key)
    assert isinstance(rebuilt_v2, GenerationRequest)
    assert rebuilt_v2.multimodal_params.multimodal_input.multimodal_uuids is None

    queue_v3 = _Queue()
    assert proxy_send_request(queue_v3, req, mode="strict", peer_protocol_minor=3) is True
    (raw_v3,) = queue_v3.sent
    _, _, payload_v3 = unpack_raw_frame(raw_v3, queue_v3.hmac_key)
    wire_v3 = pb.session_pb2.ClientMessage.FromString(payload_v3).submit_batch.requests[0]
    assert wire_v3.mm.has_null_uuids
    (rebuilt_v3,) = worker_decode_raw_frame(raw_v3, queue_v3.hmac_key)
    assert isinstance(rebuilt_v3, GenerationRequest)
    assert rebuilt_v3.multimodal_params.multimodal_input.multimodal_uuids == [None]


def test_enqueue_failure_releases_verified_embedding_handle_once_inside_pod_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.base_worker import BaseWorker

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    cuda_handle = _cuda_handle()
    descriptor = encode_external_tensor_handle(cuda_handle)
    descriptor.request_export_index = 0

    msg = encode_generation_requests(
        [_request(dp=DisaggregatedParams(request_type="context_only"), request_id=707)],
        strict=True,
    )
    wire = msg.submit_batch.requests[0]
    wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS
    wire.mm.embedding_items.add().handle.CopyFrom(descriptor)
    entries = wire.mm.embedding_structure.mapping.entries
    entries.add(path="method_key").i64_value = 3
    entries.add(path="producer_pid").i64_value = 123
    entries.add(path="payload").embedding_index = 0
    wire.mm.disagg_embedding_handles.append(descriptor)

    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)

    class _FakeWorker:
        rank = 0
        proxy_holds_results = True
        postproc_queues = None
        enable_postprocess_parallel = False

        def __init__(self) -> None:
            self._results: dict = {}
            self._wire_request_origins: dict = {}
            self._wire_external_tensor_result_clients: set = set()

        def start(self) -> None:
            return None

        def _get_logprob_params(self, _req: GenerationRequest) -> None:
            return None

        def _enqueue_request(self, _req: GenerationRequest) -> int:
            raise RuntimeError("enqueue boom")

        def _handle_background_error(self) -> None:
            return None

    fake_worker = _FakeWorker()
    with pytest.raises(RuntimeError, match="enqueue boom"):
        BaseWorker.submit(cast(BaseWorker, fake_worker), rebuilt)
    assert len(released) == 1
    assert released[0]["storage_handle"] == cuda_handle["storage_handle"]


@pytest.mark.parametrize("transport", ["nixl", "shm_or_blob", "cuda"])
def test_worker_rejects_item_metadata_path_collision_with_external_handle(
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    if transport == "nixl":
        descriptor = encode_external_tensor_handle(_nixl_handle())
    elif transport == "shm_or_blob":
        descriptor = encode_external_tensor_handle(_blob_handle())
    else:
        descriptor = encode_external_tensor_handle(_cuda_handle())
    descriptor.request_export_index = 0

    msg = encode_generation_requests([_request(request_id=708)], strict=True)
    wire = msg.submit_batch.requests[0]
    wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    wire.mm.model_inputs.add(
        path=f"{MULTIMODAL_ENCODER_ITEM_METADATA_KEY}.payload"
    ).external_tensor.CopyFrom(descriptor)
    wire.mm.item_metadata.SetInParent()
    wire.mm.item_metadata.item_refs.add(modality="image", index=0)

    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert MULTIMODAL_ENCODER_ITEM_METADATA_KEY in err.error_msg
    assert len(released) == (1 if transport == "cuda" else 0)


def test_worker_rejects_unreferenced_embedding_items_and_releases_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    used_handle = _cuda_handle()
    unused_handle = _cuda_handle()
    unused_handle["storage_handle"] = base64.b64encode(b"S" * 64).decode("ascii")
    used_desc = encode_external_tensor_handle(used_handle)
    used_desc.request_export_index = 0
    unused_desc = encode_external_tensor_handle(unused_handle)
    unused_desc.request_export_index = 1

    msg = encode_generation_requests([_request(request_id=709)], strict=True)
    wire = msg.submit_batch.requests[0]
    wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS
    wire.mm.embedding_items.add().handle.CopyFrom(used_desc)
    wire.mm.embedding_items.add().handle.CopyFrom(unused_desc)
    wire.mm.embedding_structure.sequence.values.add().embedding_index = 0

    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "Unreferenced multimodal embedding_items" in err.error_msg
    assert len(released) == 2


@pytest.mark.parametrize("transport", ["nixl", "cuda"])
def test_worker_rejects_mode_none_with_external_tensor_payload_and_releases_once(
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    descriptor = encode_external_tensor_handle(
        _nixl_handle() if transport == "nixl" else _cuda_handle()
    )
    descriptor.request_export_index = 0

    msg = encode_generation_requests([_request(request_id=710)], strict=True)
    wire = msg.submit_batch.requests[0]
    wire.mm.mode = pb.request_pb2.MULTIMODAL_MODE_NONE
    wire.mm.model_inputs.add(path="image.pixel_values").external_tensor.CopyFrom(descriptor)

    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "MULTIMODAL_MODE_NONE" in err.error_msg
    assert len(released) == (1 if transport == "cuda" else 0)


def test_proxy_send_request_off_mode_is_noop_for_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    tensor = torch.full((2, 2), 3.0)
    local_handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    cuda_handle = _cuda_handle()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [local_handle]})
    disagg = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[local_handle],
        mrope_position_ids_handle=cuda_handle,
    )
    req = _request(mm, disagg, request_id=711)
    queue = _Queue()

    assert proxy_send_request(queue, req, mode="off") is False
    assert queue.sent == []
    assert released == []
    # Local handle was neither consumed nor released.
    assert SharedTensorContainer.from_dict(local_handle).get_local_view() is tensor


def test_shared_local_handle_across_model_inputs_and_embeddings_materializes_once() -> None:
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    local_dict = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    local_proto = encode_external_tensor_handle(local_dict)

    # Same local handle referenced across model_inputs (dict + protobuf copy) and embeddings.
    mm = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": local_dict,
                "pixel_values_proto": local_proto,
            },
            "multimodal_embedding": [dict(local_dict), local_proto],
        }
    )
    msg = encode_generation_requests([_request(mm, request_id=712)], strict=True)
    decoded = decode_request_proto(msg.submit_batch.requests[0]).mm
    assert decoded is not None
    model_inputs = cast(dict[str, torch.Tensor], decoded["model_inputs"])
    embeddings = cast(list[torch.Tensor], decoded["embeddings"])
    assert torch.equal(model_inputs["image.pixel_values"], tensor)
    assert torch.equal(model_inputs["image.pixel_values_proto"], tensor)
    assert len(embeddings) == 2
    assert torch.equal(embeddings[0], tensor)
    assert torch.equal(embeddings[1], tensor)

    # Same local handle (dict copy + protobuf copy) also works on legacy v1.2 wire.
    legacy_tensor = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    legacy_dict = SharedTensorContainer.from_tensor(legacy_tensor, local=True).dump_to_dict()
    legacy_proto = encode_external_tensor_handle(legacy_dict)
    legacy_mm = MultimodalParams(
        multimodal_data={
            "image": {"a": legacy_dict, "b": legacy_proto},
            "multimodal_embedding": [dict(legacy_dict), legacy_proto],
        }
    )
    legacy_msg = encode_generation_requests(
        [_request(legacy_mm, request_id=716)], strict=True, legacy_multimodal=True
    )
    legacy_decoded = decode_request_proto(legacy_msg.submit_batch.requests[0]).mm
    assert legacy_decoded is not None
    legacy_inputs = cast(dict[str, torch.Tensor], legacy_decoded["model_inputs"])
    assert torch.equal(legacy_inputs["image.a"], legacy_tensor)
    assert torch.equal(legacy_inputs["image.b"], legacy_tensor)
    assert torch.equal(legacy_inputs["multimodal_embedding.__list__.0"], legacy_tensor)
    assert torch.equal(legacy_inputs["multimodal_embedding.__list__.1"], legacy_tensor)

    # Rollback on late encode error restores the single local token cleanly.
    tensor2 = torch.full((2, 2), 5.0)
    local_dict2 = SharedTensorContainer.from_tensor(tensor2, local=True).dump_to_dict()
    failing_mm = MultimodalParams(
        multimodal_data={
            "image": {"a": local_dict2, "b": encode_external_tensor_handle(local_dict2)},
            "multimodal_embedding": [dict(local_dict2), object()],
        }
    )
    queue = _Queue()
    assert proxy_send_request(queue, _request(failing_mm, request_id=713), mode="auto") is False
    reset_global_wire_stats()
    assert SharedTensorContainer.from_dict(local_dict2).get_local_view() is tensor2


@pytest.mark.parametrize(
    ("mode", "field_kind", "expected_msg"),
    [
        (
            pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            "legacy_embeddings",
            "MULTIMODAL_MODE_MEDIA cannot carry multimodal embeddings",
        ),
        (
            pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            "v13_embeddings",
            "MULTIMODAL_MODE_MEDIA cannot carry multimodal embeddings",
        ),
        (
            pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            "v13_embeddings",
            "MULTIMODAL_MODE_PREPROCESSED cannot carry embedding_items or embedding_structure",
        ),
        (
            pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS,
            "empty",
            "MULTIMODAL_MODE_EMBEDDINGS requires an embeddings payload",
        ),
        (
            pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS,
            "null_structure",
            "MULTIMODAL_MODE_EMBEDDINGS requires an embeddings payload",
        ),
    ],
)
def test_decode_multimodal_rejects_mode_payload_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    mode: int,
    field_kind: str,
    expected_msg: str,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    msg = encode_generation_requests([_request(request_id=714)], strict=True)
    wire = msg.submit_batch.requests[0]
    wire.mm.mode = mode
    expect_release = 0
    if field_kind == "legacy_embeddings":
        wire.mm.embeddings.add(
            item_index=0,
            tensor=pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_F32, shape=[1], inline_bytes=struct.pack("<f", 1.0)
            ),
        )
    elif field_kind == "v13_embeddings":
        desc = encode_external_tensor_handle(_cuda_handle())
        desc.request_export_index = 0
        wire.mm.embedding_items.add().handle.CopyFrom(desc)
        wire.mm.embedding_structure.sequence.values.add().embedding_index = 0
        expect_release = 1
    elif field_kind == "null_structure":
        wire.mm.embedding_structure.null_value.SetInParent()

    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert expected_msg in err.error_msg
    assert len(released) == expect_release


def test_mixed_pre_encoded_and_native_handles_have_distinct_export_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    pre_handle = _cuda_handle()
    pre_desc = encode_external_tensor_handle(pre_handle)
    pre_desc.request_export_index = 0

    native_handle = _cuda_handle()
    native_handle["storage_handle"] = base64.b64encode(b"N" * 64).decode("ascii")

    # Pre-encoded handle with request_export_index=0 in model_inputs + native handle dict in disagg.
    mm = MultimodalParams(
        multimodal_data={
            "mrope_config": {"mrope_position_ids": pre_desc},
            "multimodal_embedding": [pre_desc],
        }
    )
    disagg = DisaggregatedParams(
        request_type="context_only",
        mrope_position_deltas_handle=native_handle,
    )
    msg = encode_generation_requests([_request(mm, disagg, request_id=715)], strict=True)
    wire = msg.submit_batch.requests[0]

    pre_wire = wire.mm.embedding_items[0].handle
    native_wire = wire.mm.mrope_position_deltas
    assert pre_wire.request_export_index == 0
    assert native_wire.request_export_index != pre_wire.request_export_index

    # Worker rejects disagg-only mrope_position_deltas_handle (not attached to multimodal_data)
    # and must release BOTH distinct handles (no index collision dropping one).
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert len(released) == 2
    assert {h["storage_handle"] for h in released} == {
        pre_handle["storage_handle"],
        native_handle["storage_handle"],
    }


def test_proxy_send_request_deduplicates_pre_encoded_export_index_on_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    desc = encode_external_tensor_handle(_cuda_handle())
    desc.request_export_index = 0
    mm = pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS)
    mm.embedding_items.add().handle.CopyFrom(desc)
    mm.model_inputs.add(path="image.a").external_tensor.CopyFrom(desc)
    req = _request(cast(MultimodalParams, mm), request_id=717)

    # Strict protocol rejection releases the shared export index only once.
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="protocol v1.3"):
        proxy_send_request(queue, req, mode="strict", peer_protocol_minor=2)
    assert len(released) == 1

    # Async drop callback also releases the shared export index only once.
    class _AsyncDropSender:
        def __init__(self) -> None:
            self.on_drop = None

        def send(self, _frame: object, *, on_drop=None, **_kwargs: object) -> bool:
            self.on_drop = on_drop
            return True

    released.clear()
    sender = _AsyncDropSender()
    assert proxy_send_request(queue, req, mode="strict", request_sender=sender) is True
    assert sender.on_drop is not None
    sender.on_drop()
    assert len(released) == 1

    # Synchronous send_raw ZMQError releases the shared export index once in both auto and strict.
    import zmq

    class _FailingQueue(_Queue):
        def send_raw(self, data: bytes) -> None:
            raise zmq.ZMQError(zmq.ENOTSOCK)

    for wire_mode in ("auto", "strict"):
        released.clear()
        with pytest.raises(zmq.ZMQError):
            proxy_send_request(_FailingQueue(), req, mode=wire_mode)
        assert len(released) == 1


def test_unindexed_protobuf_handles_share_identity_cache_without_mutating_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pre_raw = _cuda_handle()
    pre_indexed = encode_external_tensor_handle(pre_raw)
    pre_indexed.request_export_index = 0

    raw_shared = _cuda_handle()
    raw_shared["storage_handle"] = base64.b64encode(b"S" * 64).decode("ascii")
    shared_unindexed = encode_external_tensor_handle(raw_shared)
    assert not shared_unindexed.HasField("request_export_index")

    raw_distinct = _cuda_handle()
    raw_distinct["storage_handle"] = base64.b64encode(b"D" * 64).decode("ascii")
    distinct_unindexed = encode_external_tensor_handle(raw_distinct)
    assert not distinct_unindexed.HasField("request_export_index")

    mm = MultimodalParams(
        multimodal_data={
            "image": {
                "pre": pre_indexed,
                "first": shared_unindexed,
                "second": shared_unindexed,
                "other": distinct_unindexed,
            }
        }
    )
    msg = encode_generation_requests([_request(mm, request_id=718)], strict=True)
    wire = msg.submit_batch.requests[0]
    by_path = {entry.path: entry.external_tensor for entry in wire.mm.model_inputs}

    # Caller protobuf inputs were not mutated in place.
    assert not shared_unindexed.HasField("request_export_index")
    assert not distinct_unindexed.HasField("request_export_index")

    # Shared unindexed protobuf gets one shared request_export_index avoiding pre_indexed (0)
    # and distinct from the other unindexed protobuf handle.
    assert by_path["image.pre"].request_export_index == 0
    assert by_path["image.first"].HasField("request_export_index")
    assert (
        by_path["image.first"].request_export_index == by_path["image.second"].request_export_index
    )
    assert by_path["image.first"].request_export_index != 0
    assert by_path["image.other"].HasField("request_export_index")
    assert by_path["image.other"].request_export_index not in {
        0,
        by_path["image.first"].request_export_index,
    }

    # Worker decodes both references to the exact same descriptor dict so one-shot
    # MultimodalParams.to_tensor() consumes the shared export only once.
    decoded_inputs = decode_request_proto(wire).mm["model_inputs"]
    assert decoded_inputs["image.first"] is decoded_inputs["image.second"]
    assert decoded_inputs["image.first"] is not decoded_inputs["image.other"]

    consumed: list[str] = []

    class _FakeContainer:
        def __init__(self, handle: dict) -> None:
            self._handle = handle
            self.method_key = handle["method_key"]

        def get_local_view(self) -> torch.Tensor:
            consumed.append(self._handle["storage_handle"])
            return torch.zeros((2, 2), dtype=torch.float32)

    monkeypatch.setattr(
        SharedTensorContainer,
        "from_dict",
        staticmethod(lambda handle: _FakeContainer(handle)),
    )
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    rebuilt_handles = rebuilt.multimodal_params.multimodal_data["image"]
    assert rebuilt_handles["first"] is rebuilt_handles["second"]
    assert rebuilt_handles["first"] is not rebuilt_handles["other"]

    rebuilt.multimodal_params.to_tensor("multimodal_data")
    rebuilt_image = rebuilt.multimodal_params.multimodal_data["image"]
    assert rebuilt_image["first"] is rebuilt_image["second"]
    assert rebuilt_image["first"] is not rebuilt_image["other"]
    assert len(consumed) == 3
    assert consumed.count(pre_raw["storage_handle"]) == 1
    assert consumed.count(raw_shared["storage_handle"]) == 1
    assert consumed.count(raw_distinct["storage_handle"]) == 1


def _distinct_cuda_handle(offset: int) -> dict:
    handle = _cuda_handle()
    tag = bytes([offset & 0xFF])
    handle["storage_handle"] = _b64(b"\x03c" + tag * 64)
    handle["ref_counter_offset"] = offset
    return handle


def test_worker_publish_responses_releases_unsent_lane_encoder_exports_on_send_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    l0_mm = _distinct_cuda_handle(10)
    l1_mm = _distinct_cuda_handle(20)
    l1_ids = _distinct_cuda_handle(21)
    l1_deltas = _distinct_cuda_handle(22)
    l2_mm = _distinct_cuda_handle(30)

    class _FailingQueue(_Queue):
        def send_raw(self, data: bytes) -> None:
            raise RuntimeError("transport send boom")

    q0, q1, q2 = _Queue(), _FailingQueue(), _Queue()
    cid0 = (0 << FRONTEND_ID_SHIFT) | 11
    cid1 = (1 << FRONTEND_ID_SHIFT) | 12
    cid2 = (2 << FRONTEND_ID_SHIFT) | 13
    worker = SimpleNamespace(
        result_queue=q0,
        frontend_result_queues=[q0, q1, q2],
        _refused_client_ids=set(),
        _results={},
        _has_background_error=lambda: False,
        _pop_result=lambda _: None,
        _wire_external_tensor_result_clients={cid0, cid1, cid2},
    )
    responses = [
        ZmqStepResponse(
            cid0,
            cid0,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l0_mm]
            ),
        ),
        ZmqStepResponse(
            cid1,
            cid1,
            result=ZmqStepResult(
                output_token_ids=[[]],
                is_final=True,
                mm_embedding_handles=[l1_mm],
                mrope_position_ids_handle=l1_ids,
                mrope_position_deltas_handle=l1_deltas,
            ),
        ),
        ZmqStepResponse(
            cid2,
            cid2,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l2_mm]
            ),
        ),
    ]

    worker_bridge.reset_worker_wire_state()
    try:
        with pytest.raises(RuntimeError, match="transport send boom"):
            worker_publish_responses(worker, responses, mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert len(q0.sent) == 1
    assert q2.sent == []
    released_offsets = [handle["ref_counter_offset"] for handle in released]
    assert l0_mm["ref_counter_offset"] not in released_offsets
    assert sorted(released_offsets) == [20, 21, 22, 30]


def test_worker_publish_responses_releases_encoder_exports_when_send_returns_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released = _record_releases(monkeypatch)
    mm_handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    ids_handle = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    queue = _Queue()
    worker = _publishing_worker(queue, {91})
    rsp = ZmqStepResponse(
        91,
        91,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[mm_handle],
            mrope_position_ids_handle=ids_handle,
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "send_raw_proto", lambda *_a, **_kw: 0)
        assert worker_publish_responses(worker, [rsp], mode="strict") is True
    finally:
        worker_bridge.reset_worker_wire_state()

    assert {handle["storage_handle"] for handle in released} == {
        mm_handle["storage_handle"],
        ids_handle["storage_handle"],
    }
    assert len(released) == 2


def test_worker_publish_responses_releases_all_lane_exports_on_mid_batch_encode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    l0_mm = _distinct_cuda_handle(40)
    l1_mm = _distinct_cuda_handle(41)
    l2_mm = _distinct_cuda_handle(42)

    q0, q1, q2 = _Queue(), _Queue(), _Queue()
    cid0 = (0 << FRONTEND_ID_SHIFT) | 21
    cid1 = (1 << FRONTEND_ID_SHIFT) | 22
    cid2 = (2 << FRONTEND_ID_SHIFT) | 23
    worker = SimpleNamespace(
        result_queue=q0,
        frontend_result_queues=[q0, q1, q2],
        _refused_client_ids=set(),
        _results={},
        _has_background_error=lambda: False,
        _pop_result=lambda _: None,
        _wire_external_tensor_result_clients={cid0, cid1, cid2},
    )
    responses = [
        ZmqStepResponse(
            cid0,
            cid0,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l0_mm]
            ),
        ),
        ZmqStepResponse(
            cid1,
            cid1,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l1_mm]
            ),
        ),
        ZmqStepResponse(
            cid2,
            cid2,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l2_mm]
            ),
        ),
    ]

    orig_encode = worker_bridge.encode_step_responses_bytes
    calls = 0

    def _fail_second_lane(rsps: list[object], **kwargs: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("mid-batch encode boom")
        return orig_encode(rsps, **kwargs)

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _fail_second_lane)
        with pytest.raises(RuntimeError, match="mid-batch encode boom"):
            worker_publish_responses(worker, responses, mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert q0.sent == [] and q1.sent == [] and q2.sent == []
    assert sorted(handle["ref_counter_offset"] for handle in released) == [40, 41, 42]


def test_worker_publish_responses_no_double_release_when_isolated_and_send_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    isolated_mm = _distinct_cuda_handle(50)
    healthy_mm = _distinct_cuda_handle(51)

    class _FailingQueue(_Queue):
        def send_raw(self, data: bytes) -> None:
            raise RuntimeError("lane send failed")

    queue = _FailingQueue()
    worker = _publishing_worker(queue, {102})
    responses = [
        ZmqStepResponse(
            101,
            101,
            result=ZmqStepResult(
                output_token_ids=[[]],
                is_final=True,
                is_request_done=True,
                mm_embedding_handles=[isolated_mm],
            ),
        ),
        ZmqStepResponse(
            102,
            102,
            result=ZmqStepResult(
                output_token_ids=[[]],
                is_final=True,
                is_request_done=True,
                mm_embedding_handles=[healthy_mm],
            ),
        ),
    ]

    worker_bridge.reset_worker_wire_state()
    try:
        with pytest.raises(RuntimeError, match="lane send failed"):
            worker_publish_responses(worker, responses, mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert sorted(handle["ref_counter_offset"] for handle in released) == [50, 51]


def test_worker_publish_responses_unlinks_shm_and_releases_exports_on_send_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pathlib

    from google.protobuf.message import Message as ProtoMessage

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.executor.zmq_wire.codec import RawTensor

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    created_shm: list[pathlib.Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes) -> ProtoMessage:
        loc = orig_write(data)
        created_shm.append(wc._shm_path_for_name(loc.name))
        return loc

    class _FailingQueue(_Queue):
        def send_raw(self, data: bytes) -> None:
            raise RuntimeError("shm frame send failed")

    mm_handle = _distinct_cuda_handle(60)
    big_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 70000),
        data=b"\x00" * (70000 * 4),
    )
    queue = _FailingQueue()
    worker = _publishing_worker(queue, {103})
    rsp = ZmqStepResponse(
        103,
        103,
        result=ZmqStepResult(
            output_token_ids=[[42]],
            is_final=True,
            is_request_done=True,
            generation_logits=big_logits,
            mm_embedding_handles=[mm_handle],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(wc, "write_shm_bytes", _recording_write)
        with pytest.raises(RuntimeError, match="shm frame send failed"):
            worker_publish_responses(worker, [rsp], mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert len(created_shm) == 1
    assert not created_shm[0].exists()
    assert [handle["ref_counter_offset"] for handle in released] == [60]


def test_worker_publish_responses_post_send_error_preserves_delivered_lane_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    l0_mm = _distinct_cuda_handle(70)
    l1_mm = _distinct_cuda_handle(71)
    q0, q1 = _Queue(), _Queue()
    cid0 = (0 << FRONTEND_ID_SHIFT) | 31
    cid1 = (1 << FRONTEND_ID_SHIFT) | 32
    worker = SimpleNamespace(
        result_queue=q0,
        frontend_result_queues=[q0, q1],
        _refused_client_ids=set(),
        _results={},
        _has_background_error=lambda: False,
        _pop_result=lambda _: None,
        _wire_external_tensor_result_clients={cid0, cid1},
    )
    responses = [
        ZmqStepResponse(
            cid0,
            cid0,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l0_mm]
            ),
        ),
        ZmqStepResponse(
            cid1,
            cid1,
            result=ZmqStepResult(
                output_token_ids=[[]], is_final=True, mm_embedding_handles=[l1_mm]
            ),
        ),
    ]

    def _uncaught_stat_error(_field: str, _delta: int = 1) -> None:
        raise TypeError("unexpected post-send stat failure")

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "_bump_stat", _uncaught_stat_error)
        with pytest.raises(TypeError, match="unexpected post-send stat failure"):
            worker_publish_responses(worker, responses, mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert len(q0.sent) == 1
    assert q1.sent == []
    assert [handle["ref_counter_offset"] for handle in released] == [71]


def test_worker_publish_responses_auto_mode_pickle_fallback_preserves_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    mm_handle = _distinct_cuda_handle(80)
    queue = _Queue()
    worker = _publishing_worker(queue, {104})
    rsp = ZmqStepResponse(
        104,
        104,
        result=ZmqStepResult(
            output_token_ids=[[]], is_final=True, mm_embedding_handles=[mm_handle]
        ),
    )
    fallback_out: list[object] = []

    def _recoverable_encode_err(*_a: object, **_kw: object) -> bytes:
        raise ValueError("simulated recoverable encode failure")

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _recoverable_encode_err)
        assert (
            worker_publish_responses(
                worker, [rsp], mode="auto", fallback_responses_out=fallback_out
            )
            is False
        )
    finally:
        worker_bridge.reset_worker_wire_state()

    assert queue.sent == []
    assert len(fallback_out) == 1
    assert released == []
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    reset_global_wire_stats()


def test_worker_publish_responses_releases_deduped_sibling_exports_on_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    first_mm = _distinct_cuda_handle(90)
    second_mm = _distinct_cuda_handle(91)

    queue = _Queue()
    worker = _publishing_worker(queue, {105})
    rsp_first = ZmqStepResponse(
        105,
        105,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=False,
            is_request_done=False,
            mm_embedding_handles=[first_mm],
        ),
    )
    rsp_second = ZmqStepResponse(
        105,
        105,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[second_mm],
        ),
    )
    orig_encode = worker_bridge.encode_step_responses_bytes

    def _fail_second_item(rsps: list[object], **kwargs: object) -> bytes:
        if any(item is rsp_second for item in rsps):
            raise ValueError("simulated encode failure on second response")
        return orig_encode(rsps, **kwargs)

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _fail_second_item)
        assert worker_publish_responses(worker, [rsp_first, rsp_second], mode="strict") is True
    finally:
        worker_bridge.reset_worker_wire_state()

    assert len(queue.sent) == 1
    _, _, payload = unpack_raw_frame(queue.sent[0], queue.hmac_key)
    smsg = pb.session_pb2.ServerMessage.FromString(payload)
    decoded = decode_step_frame(smsg.frame)
    assert len(decoded) == 1
    assert decoded[0].has_error()
    assert sorted(handle["ref_counter_offset"] for handle in released) == [90, 91]


def test_worker_publish_responses_oserror_retry_skips_deduped_sibling_for_victim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    sib_mm = _distinct_cuda_handle(92)
    bad_mm = _distinct_cuda_handle(93)
    other_mm = _distinct_cuda_handle(94)

    queue = _Queue()
    worker = _publishing_worker(queue, {106, 107})
    rsp_sib = ZmqStepResponse(
        106,
        106,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=False,
            is_request_done=False,
            mm_embedding_handles=[sib_mm],
        ),
    )
    rsp_bad = ZmqStepResponse(
        106,
        106,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[bad_mm],
        ),
    )
    rsp_other = ZmqStepResponse(
        107,
        107,
        result=ZmqStepResult(
            output_token_ids=[[7]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[other_mm],
        ),
    )

    orig_encode = worker_bridge.encode_step_responses_bytes
    repaired_calls = 0

    def _oserror_then_oversized(rsps: list[object], **kwargs: object) -> bytes:
        nonlocal repaired_calls
        if any(item is rsp_bad for item in rsps):
            raise OSError("simulated /dev/shm ENOSPC")
        # Single-item probe for rsp_sib returns a larger payload than rsp_other so a buggy
        # victim selector that fails to skip isolated_bad_cids would re-isolate rsp_sib.
        if len(rsps) == 1 and rsps[0] is rsp_sib:
            return orig_encode(rsps, **kwargs) + b"\x00" * 512
        if len(rsps) > 1 and kwargs.get("max_inline_bytes") is not None:
            repaired_calls += 1
            if repaired_calls == 1:
                raise ValueError("combined repaired frame exceeds inline cap")
        return orig_encode(rsps, **kwargs)

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _oserror_then_oversized)
        assert (
            worker_publish_responses(worker, [rsp_sib, rsp_bad, rsp_other], mode="strict") is True
        )
    finally:
        worker_bridge.reset_worker_wire_state()

    assert len(queue.sent) == 1
    assert sorted(handle["ref_counter_offset"] for handle in released) == [92, 93, 94]


def test_release_exported_handles_continues_after_per_handle_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmResult, release_undelivered_response

    h_a = _distinct_cuda_handle(95)
    h_b = _distinct_cuda_handle(96)
    h_c = _distinct_cuda_handle(97)
    attempted: list[int] = []

    def _fail_middle(handle: dict) -> None:
        offset = handle["ref_counter_offset"]
        attempted.append(offset)
        if offset == 96:
            raise RuntimeError("simulated IPC release failure")

    monkeypatch.setattr(SharedTensorContainer, "release_dict", staticmethod(_fail_middle))

    res = LlmResult(
        b"",
        SimpleNamespace(
            mm_embedding_handles=[h_a, h_b],
            mrope_position_ids_handle=h_c,
            mrope_position_deltas_handle=None,
        ),
        is_final=True,
    )
    rsp = SimpleNamespace(client_id=108, request_id=108, result=res)

    release_undelivered_response(rsp)

    assert attempted == [95, 96, 97]


def test_worker_publish_responses_releases_exports_once_when_abort_request_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    mm_handle = _distinct_cuda_handle(98)
    queue = _Queue()
    worker = _publishing_worker(queue, {109})

    def _abort_boom(_cid: int) -> None:
        raise RuntimeError("abort failed")

    worker.abort_request = _abort_boom
    rsp = ZmqStepResponse(
        109,
        109,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=False,
            is_request_done=False,
            mm_embedding_handles=[mm_handle],
        ),
    )

    def _encode_boom(*_a: object, **_kw: object) -> bytes:
        raise ValueError("simulated strict encode failure")

    worker_bridge.reset_worker_wire_state()
    try:
        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _encode_boom)
        with pytest.raises(RuntimeError, match="abort failed"):
            worker_publish_responses(worker, [rsp], mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert queue.sent == []
    assert [handle["ref_counter_offset"] for handle in released] == [98]


def test_worker_publish_responses_pre_encode_abort_error_releases_sibling_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(handle)),
    )

    refused_mm = _distinct_cuda_handle(99)
    sibling_mm = _distinct_cuda_handle(100)
    queue = _Queue()
    worker = _publishing_worker(queue, {111})

    def _abort_boom(_cid: int) -> None:
        raise RuntimeError("pre-encode abort failed")

    worker.abort_request = _abort_boom
    rsp_refused = ZmqStepResponse(
        110,
        110,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=False,
            is_request_done=False,
            mm_embedding_handles=[refused_mm],
        ),
    )
    rsp_sibling = ZmqStepResponse(
        111,
        111,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[sibling_mm],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        with pytest.raises(RuntimeError, match="pre-encode abort failed"):
            worker_publish_responses(worker, [rsp_refused, rsp_sibling], mode="strict")
    finally:
        worker_bridge.reset_worker_wire_state()

    assert queue.sent == []
    assert sorted(handle["ref_counter_offset"] for handle in released) == [99, 100]


@pytest.mark.parametrize(
    "bad_embeddings",
    [
        [torch.ones((2, 4)), None],
        (torch.ones((2, 4)), None),
        [None],
        [torch.ones((2, 4)), (torch.ones((1, 4)), None)],
        {"image": [torch.ones((2, 4)), None]},
        [{"mm_embeddings": None, "fps": None}],
        {"image": [{"mm_embeddings": None, "fps": None}]},
        [{"fps": None}],
        {"image": [{"fps": None}]},
        {"image": {"fps": None}},
        {"image": None},
    ],
)
def test_v1_3_flat_embedding_list_with_missing_entries_is_rejected(
    bad_embeddings: object,
) -> None:
    queue = _Queue()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": bad_embeddings})
    assert proxy_send_request(queue, _request(mm), mode="strict")
    (raw,) = queue.sent
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "missing items" in err.error_msg


def test_v1_3_flat_embedding_none_entry_releases_sibling_handle_and_preserves_nested_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    cuda_handle = _cuda_handle()
    queue = _Queue()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [cuda_handle, None]})
    assert proxy_send_request(queue, _request(mm), mode="strict")
    (raw,) = queue.sent
    (err,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(err, ErrorResponse)
    assert "missing items" in err.error_msg
    assert released == [_with_host(cuda_handle)]

    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    nested_list = [{"mm_embeddings": tensor, "fps": None, "extra": [1, None]}]
    rebuilt_list, _ = _round_trip(
        _request(MultimodalParams(multimodal_data={"multimodal_embedding": nested_list}))
    )
    _assert_payload(rebuilt_list.multimodal_params.embeddings, nested_list)

    modality_map = {
        "audio": tensor[:1],
        "image": [{"mm_embeddings": tensor, "item_size": torch.tensor([2]), "fps": None}],
    }
    rebuilt_map, _ = _round_trip(
        _request(MultimodalParams(multimodal_data={"multimodal_embedding": modality_map}))
    )
    _assert_payload(rebuilt_map.multimodal_params.embeddings, modality_map)

    handle_with_nullable_meta = _cuda_handle()
    handle_with_nullable_meta["metadata"] = {"options": (True, None, b"")}
    rebuilt_handle, _ = _round_trip(
        _request(
            MultimodalParams(multimodal_data={"multimodal_embedding": [handle_with_nullable_meta]})
        )
    )
    assert rebuilt_handle.multimodal_params.embeddings == [_with_host(handle_with_nullable_meta)]


def test_two_hop_torch_shm_preserves_inferred_host_across_distinct_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_host = ["encoder-host"]
    monkeypatch.setattr(socket, "gethostname", lambda: current_host[0])

    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    assert "host_id" not in handle

    # Hop 1: encoder worker publishes Torch SHM handle to encoder frontend on encoder-host.
    enc_queue = _Queue()
    worker = _publishing_worker(enc_queue, {89})
    rsp = ZmqStepResponse(
        89,
        89,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[handle],
        ),
    )
    assert worker_publish_responses(worker, [rsp], mode="strict")
    (enc_raw,) = enc_queue.sent
    (enc_rsp,) = proxy_decode_raw_frame(enc_raw, enc_queue.hmac_key)
    assert isinstance(enc_rsp, ZmqStepResponse)
    (forwarded_handle,) = enc_rsp.result.mm_embedding_handles
    assert forwarded_handle["host_id"] == "encoder-host"

    # Simulate JSON/HTTP forwarding as a plain dict to a prefill frontend on another host.
    forwarded_dict = dict(forwarded_handle)
    current_host[0] = "prefill-host"
    with pytest.raises(ValueError, match="another host"):
        encode_external_tensor_handle(forwarded_dict)
    with pytest.raises(ValueError, match="another host"):
        SharedTensorContainer.from_dict(forwarded_dict)
    prefill_queue = _Queue()
    mm_remote = MultimodalParams(multimodal_data={"multimodal_embedding": [forwarded_dict]})
    dp_remote = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[forwarded_dict],
        multimodal_hashes=[[1] * 8],
    )
    with pytest.raises(StrictProtoWireError, match="another host"):
        proxy_send_request(prefill_queue, _request(mm_remote, dp_remote), mode="strict")
    assert prefill_queue.sent == []

    # Hop 2 on the same host succeeds, preserves host_id, and materializes the original tensor.
    current_host[0] = "encoder-host"
    mm_local = MultimodalParams(multimodal_data={"multimodal_embedding": [forwarded_dict]})
    dp_local = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[forwarded_dict],
        multimodal_hashes=[[1] * 8],
    )
    rebuilt, wire = _round_trip(_request(mm_local, dp_local))
    assert wire.mm.embedding_items[0].handle.shm_or_blob.torch_shm.host_id == "encoder-host"
    assert rebuilt.multimodal_params.embeddings[0]["host_id"] == "encoder-host"
    rebuilt.multimodal_params.to_tensor("multimodal_data")
    (restored,) = rebuilt.multimodal_params.embeddings
    torch.testing.assert_close(restored, tensor)


def test_to_handle_rolls_back_created_handles_on_partial_export_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = _record_releases(monkeypatch)
    created: list[dict[str, object]] = []
    real_from_tensor = SharedTensorContainer.from_tensor

    def _fail_second_export(tensor: torch.Tensor) -> SharedTensorContainer:
        if created:
            raise RuntimeError("second export failed")
        container = real_from_tensor(tensor)

        class _RecordingContainer:
            def dump_to_dict(self) -> dict[str, object]:
                handle = container.dump_to_dict()
                created.append(handle)
                return handle

        return _RecordingContainer()  # type: ignore[return-value]

    monkeypatch.setattr(SharedTensorContainer, "from_tensor", staticmethod(_fail_second_export))
    first, second = torch.ones(2), torch.zeros(2)
    params = MultimodalParams(multimodal_data={"video": (first, second)})
    with pytest.raises(RuntimeError, match="second export failed"):
        params.to_handle("multimodal_data")
    assert len(created) == 1
    assert released == created
    assert params.multimodal_data == {"video": (first, second)}


def test_worker_decode_base_exception_releases_external_tensor_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorrt_llm.executor.zmq_wire.worker_bridge as worker_bridge

    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(
        MultimodalParams(multimodal_data={"multimodal_embedding": [handle]}),
        dp=DisaggregatedParams(
            request_type="context_only",
            multimodal_embedding_handles=[handle],
            multimodal_hashes=[[1] * 8],
        ),
        request_id=605,
    )
    queue = _Queue()
    proxy_send_request(queue, req, mode="strict")
    (raw,) = queue.sent

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise KeyError("unexpected decode bug")

    monkeypatch.setattr(worker_bridge, "_reconstruct_generation_request", _boom)
    with pytest.raises(KeyError, match="unexpected decode bug"):
        worker_decode_raw_frame(raw, queue.hmac_key, strict=True)
    assert released == [_with_host(handle)]


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(
            getattr(torch, "float8_e5m2", None),
            id="float8_e5m2",
            marks=pytest.mark.skipif(
                not hasattr(torch, "float8_e5m2"), reason="torch.float8_e5m2 unavailable"
            ),
        ),
        pytest.param(torch.complex64, id="complex64"),
    ],
)
def test_strict_wire_unsupported_dtype_releases_native_cpu_exports(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    released = _record_releases(monkeypatch)
    embed_handle = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    ids_handle = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    deltas_handle = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [embed_handle]})
    dp = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[embed_handle],
        mrope_position_ids_handle=ids_handle,
        mrope_position_deltas_handle=deltas_handle,
        multimodal_hashes=[[1] * 8],
    )
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="Unsupported external tensor dtype"):
        proxy_send_request(queue, _request(mm, dp, request_id=606), mode="strict")
    assert queue.sent == []
    assert {h["storage_handle"] for h in released} == {
        embed_handle["storage_handle"],
        ids_handle["storage_handle"],
        deltas_handle["storage_handle"],
    }
    assert len(released) == 3

    released.clear()
    dp_only_mrope = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    dp_only = DisaggregatedParams(
        request_type="context_only",
        mrope_position_ids_handle=dp_only_mrope,
    )
    with pytest.raises(StrictProtoWireError, match="Unsupported external tensor dtype"):
        proxy_send_request(queue, _request(dp=dp_only, request_id=608), mode="strict")
    assert queue.sent == []
    assert released == [_with_host(dp_only_mrope)]

    released.clear()
    res_embed = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    res_ids = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    res_deltas = SharedTensorContainer.from_tensor(torch.zeros(4, dtype=dtype)).dump_to_dict()
    pub_queue = _Queue()
    worker = _publishing_worker(pub_queue, {607})
    rsp = ZmqStepResponse(
        607,
        607,
        result=ZmqStepResult(
            output_token_ids=[[]],
            is_final=True,
            is_request_done=True,
            mm_embedding_handles=[res_embed],
            mrope_position_ids_handle=res_ids,
            mrope_position_deltas_handle=res_deltas,
        ),
    )
    assert worker_publish_responses(worker, [rsp], mode="strict")
    (rejected,) = proxy_decode_raw_frame(pub_queue.sent[0], pub_queue.hmac_key)
    assert "Unsupported external tensor dtype" in rejected.error_msg
    assert {h["storage_handle"] for h in released} == {
        res_embed["storage_handle"],
        res_ids["storage_handle"],
        res_deltas["storage_handle"],
    }
    assert len(released) == 3


def test_release_external_tensor_handle_retains_safety_checks_without_wire_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[dict] = []
    monkeypatch.setattr(
        SharedTensorContainer,
        "release_dict",
        staticmethod(lambda handle: released.append(dict(handle))),
    )
    non_wire_dtype = "torch.float8_e5m2" if hasattr(torch, "float8_e5m2") else "torch.complex64"
    itemsize = 1 if non_wire_dtype == "torch.float8_e5m2" else 8
    valid_cuda = {
        **_cuda_handle(),
        "dtype": non_wire_dtype,
        "tensor_size": [2, 2],
        "tensor_stride": [2, 1],
        "tensor_offset": 0,
        "storage_size_bytes": 4 * itemsize,
        "expires_at_unix_ms": 1,
    }
    for bad_updates in (
        {"host_id": "other-host"},
        {"dtype": "torch.bogus"},
        {"dtype": "torch.Tensor"},
        {"dtype": "float8_e5m2"},
        {"storage_handle": valid_cuda["storage_handle"] + " "},
        {"tensor_offset": 1},
        {"storage_device": 128},
        {"ref_counter_offset": 10000},
        {"device_uuid": "not-a-uuid"},
        {"extra": 1},
    ):
        release_external_tensor_handle({**valid_cuda, **bad_updates})
    release_external_tensor_handle(_nixl_handle())
    release_external_tensor_handle(_blob_handle())
    release_external_tensor_handle(
        {"method_key": 3, "local_token": 1, "producer_pid": os.getpid() + 1}
    )
    assert released == []

    release_external_tensor_handle(valid_cuda)
    assert released == [_with_host(valid_cuda)]

    released.clear()
    valid_cpu = {
        "method_key": 2,
        "tensor_size": [2, 2],
        "tensor_stride": [2, 1],
        "tensor_storage_offset": 0,
        "manager_handle": _b64(b"mgr"),
        "storage_handle": _b64(b"shm"),
        "storage_size": 4,
        "storage_dtype": non_wire_dtype,
        "expires_at_unix_ms": 1,
    }
    overflow_cpu_complex = {
        **valid_cpu,
        "storage_dtype": "torch.complex64",
    }
    for bad_cpu in (
        {"host_id": "other-host"},
        {"storage_dtype": "torch.bogus"},
        {"storage_dtype": "torch.Tensor"},
        {"manager_handle": ""},
        {"manager_handle": _b64(b"mgr") + "\n"},
        {"storage_handle": ""},
        {"tensor_storage_offset": 1},
        {"storage_size": 2**63},
        {"extra": 1},
    ):
        release_external_tensor_handle({**valid_cpu, **bad_cpu})
    for bad_storage_size in (2**61, 2**61 - 8):
        release_external_tensor_handle({**overflow_cpu_complex, "storage_size": bad_storage_size})
    assert released == []

    release_external_tensor_handle(valid_cpu)
    assert released == [_with_host(valid_cpu)]
