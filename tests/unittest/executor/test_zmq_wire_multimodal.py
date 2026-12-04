# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for multimodal state on the strict engine.v1 wire."""

from __future__ import annotations

import base64
import os
import socket
import time
from types import SimpleNamespace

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
    ZmqStepResponse,
    ZmqStepResult,
    decode_step_frame,
    encode_generation_requests,
    encode_step_responses,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.codec import decode_request_proto
from tensorrt_llm.executor.zmq_wire.tensor_handles import (
    decode_external_tensor_handle,
    encode_external_tensor_handle,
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


@pytest.mark.parametrize("kind", ["cuda", "nixl"])
def test_disagg_request_round_trip(kind: str) -> None:
    handle = _cuda_handle() if kind == "cuda" else _nixl_handle()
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
    handle["metadata"] = {"image_grid_thw": [[1, 2, 2]], "token": 2**53 + 1}
    dp = DisaggregatedParams(
        request_type="context_and_generation",
        multimodal_embedding_handles=[handle],
        multimodal_hashes=[[-(2**31), 2**31 - 1, 0, -1, 1, 2, 3, 4]],
        mrope_position_ids_handle=handle,
        mrope_position_deltas_handle=handle,
        multimodal_input_layout=layout,
        multimodal_positions=[1],
        multimodal_lengths=[3],
    )
    rebuilt, wire = _round_trip(_request(dp=dp))
    assert wire.mm.disagg_embedding_handles[0].WhichOneof("transport") == (
        "cuda_ipc" if kind == "cuda" else "nixl"
    )
    assert rebuilt.multimodal_params is None
    assert rebuilt.disaggregated_params == dp
    if kind == "cuda":
        descriptor = wire.mm.disagg_embedding_handles[0].cuda_ipc
        assert descriptor.storage_handle == b"\x03c" + bytes(range(64))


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
    assert response.result.is_final and response.result.is_request_done
    assert response.result.mm_embedding_handles == handles
    assert response.result.mrope_position_ids_handle == ids
    assert response.result.mrope_position_deltas_handle == deltas


def test_cpu_handle_is_forwarded_without_consuming_the_export_twice() -> None:
    tensor = torch.arange(20, dtype=torch.float32).reshape(4, 5)[1:, ::2]
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    handle["metadata"] = {"image_grid_thw": [[1, 2, 2]]}
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    dp = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[handle],
        multimodal_hashes=[[1] * 8],
    )
    rebuilt, wire = _round_trip(_request(mm, dp))
    assert wire.mm.embedding_items[0].handle.shm_or_blob.HasField("torch_shm")
    assert rebuilt.disaggregated_params.multimodal_embedding_handles == [handle]
    assert rebuilt.multimodal_params.embeddings == [handle]
    assert (
        rebuilt.multimodal_params.embeddings[0]
        is (rebuilt.disaggregated_params.multimodal_embedding_handles[0])
    )
    assert rebuilt.multimodal_params.to_tensor("multimodal_data") is None
    (restored,) = rebuilt.multimodal_params.embeddings
    torch.testing.assert_close(restored, tensor)
    assert restored.stride() == tensor.stride()
    assert restored.storage_offset() == tensor.storage_offset()


def test_process_local_descriptor_round_trip() -> None:
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    wire = encode_external_tensor_handle(handle)
    assert wire.WhichOneof("transport") == "local"
    restored = decode_external_tensor_handle(wire)
    assert restored == handle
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
        item_index=3,
        tensor=pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_U8, shape=[2], inline_bytes=b"ab"),
    )
    mm.model_inputs.add(path="image.flags.__list__.0", bool_value=True)
    mm.model_inputs.add(path="image.flags.__list__.1", bool_value=False)
    msg = encode_generation_requests([_request()])
    req = msg.submit_batch.requests[0]
    req.mm.CopyFrom(mm)
    (entry,) = decode_request_proto(req).mm["embeddings"]
    assert entry["item_index"] == 3
    queue = _Queue()
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, msg.SerializeToString(), queue.hmac_key)
    (rebuilt,) = worker_decode_raw_frame(raw, queue.hmac_key)
    assert isinstance(rebuilt, GenerationRequest)
    _assert_payload(
        rebuilt.multimodal_params.embeddings,
        [None, None, None, torch.tensor([97, 98], dtype=torch.uint8)],
    )
    assert rebuilt.multimodal_params.multimodal_data["image"] == {"flags": [True, False]}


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
    handle = _cuda_handle()
    dp = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=2**40,
        ctx_info_endpoint="context.example:1234",
        opaque_state=b"kv-handoff",
        first_gen_tokens=[99],
        mrope_position_ids_handle=handle,
        mrope_position_deltas_handle=handle,
    )
    rebuilt, wire = _round_trip(_request(dp=dp))
    assert wire.disagg.HasField("handoff")
    assert rebuilt.disaggregated_params == dp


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
    assert sibling.result.output_token_ids == [[41]]
    assert released == [handle]


def test_strict_send_reclaims_exports_on_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(MultimodalParams(multimodal_data={"image": {"pixels": handle}}))
    queue = _Queue()
    with pytest.raises(StrictProtoWireError, match="require protocol v1.3"):
        proxy_send_request(queue, req, mode="strict", peer_protocol_minor=2)
    assert queue.sent == []
    assert released == [handle]


def test_auto_downgrade_preserves_exports_for_pickle(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    req = _request(MultimodalParams(multimodal_data={"image": {"pixels": handle}}))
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
def test_ipc_submit_rejects_and_releases_local_handle(mode: str) -> None:
    tensor = torch.ones(3)
    handle = SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()
    req = _request(
        dp=DisaggregatedParams(request_type="context_only", mrope_position_ids_handle=handle)
    )
    queue = _Queue()
    if mode == "strict":
        with pytest.raises(StrictProtoWireError, match="across processes"):
            proxy_send_request(queue, req, mode=mode)
        assert queue.sent == []
        with pytest.raises(RuntimeError, match="missing from same-process registry"):
            SharedTensorContainer.from_dict(handle).get_local_view()
    else:
        assert proxy_send_request(queue, req, mode=mode) is False
        assert queue.sent == []
        assert SharedTensorContainer.from_dict(handle).get_local_view() is tensor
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
    assert released == [handle]


def test_expired_result_is_isolated_and_reclaims_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    handle["expires_at_unix_ms"] = time.time_ns() // 1_000_000 + 10000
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
    monkeypatch.setattr(time, "time_ns", lambda: handle["expires_at_unix_ms"] * 1_000_000)
    rejected, sibling = decode_step_frame(frame)
    assert rejected.has_error() and "has expired" in rejected.error_msg
    assert sibling.result.output_token_ids == [[41]]
    assert released == [handle]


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
    rebuilt.multimodal_params.to_device("multimodal_data", "meta")
    first, (second,) = rebuilt.multimodal_params.embeddings
    assert first.device.type == second.device.type == "meta"


def test_embedding_expiry_is_rechecked_at_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    released = _record_releases(monkeypatch)
    handle = SharedTensorContainer.from_tensor(torch.ones(2)).dump_to_dict()
    other = SharedTensorContainer.from_tensor(torch.zeros(2)).dump_to_dict()
    handle["expires_at_unix_ms"] = time.time_ns() // 1_000_000 + 10000
    rebuilt, _ = _round_trip(
        _request(
            MultimodalParams(multimodal_data={"multimodal_embedding": (handle, other, handle)})
        )
    )
    monkeypatch.setattr(time, "time_ns", lambda: handle["expires_at_unix_ms"] * 1_000_000)
    with pytest.raises(RuntimeError, match="has expired"):
        rebuilt.multimodal_params.to_tensor("multimodal_data")
    assert {entry["storage_handle"] for entry in released} == {
        handle["storage_handle"],
        other["storage_handle"],
    }
    assert len(released) == 2
